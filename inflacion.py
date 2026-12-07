import streamlit as st
import mtaurus_style as ms  # tema Taurus compartido (paleta + tipografía); mismo que el repo Sarasa
import pandas as pd
import yfinance as yf
from merval_msci import empalmar_merval, a_escala_msci
import plotly.graph_objs as go
from datetime import datetime, timedelta
import logging
import re
import textwrap
import requests
import urllib3
import time
import os
from curl_cffi import requests as cffi_requests
from retrying import retry
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import seaborn as sns
from num2words import num2words

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define consistent plot styling for dark mode
plot_style = {
    'plot_bgcolor': ms.BG_COLOR,
    'paper_bgcolor': ms.PAPER_COLOR,
    'font': dict(color=ms.TEXT_COLOR, family=ms.PLOTLY_FONT_FAMILY, size=14),
    'xaxis': dict(
        gridcolor=ms.PLOTLY_GRID,
        zerolinecolor=ms.PLOTLY_GRID,
        tickformat="%b %Y",
        tickangle=45,
        nticks=10
    ),
    'yaxis': dict(
        gridcolor=ms.PLOTLY_GRID,
        zerolinecolor=ms.PLOTLY_GRID,
        tickformat=".2f",
    ),
    'yaxis2': dict(
        gridcolor=ms.PLOTLY_GRID,
        zerolinecolor=ms.PLOTLY_GRID,
        tickformat=".2%"
    ),
    'legend': dict(
        orientation="h",
        yanchor="bottom",
        y=1.05,
        xanchor="right",
        x=1,
        font=dict(size=12, color=ms.TEXT_COLOR),
        bgcolor=ms.PLOTLY_LEGEND_BG,
        bordercolor=ms.PLOTLY_LEGEND_BORDER,
        borderwidth=1
    ),
    'template': 'plotly_dark',
    'transition_duration': 0,
    'autosize': True
}

# Color palette for multiple tickers
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

# Estilo oscuro para los gráficos Matplotlib/Seaborn (más prácticos para manejar desde el celular)
sns.set_theme(style="darkgrid")
plt.rcParams.update({
    'figure.facecolor': ms.PAPER_COLOR,
    'axes.facecolor': ms.BG_COLOR,
    'axes.edgecolor': ms.TEXT_COLOR,
    'axes.labelcolor': ms.TEXT_COLOR,
    'text.color': ms.TEXT_COLOR,
    'xtick.color': ms.TICK_COLOR,
    'ytick.color': ms.TICK_COLOR,
    'grid.color': ms.GRID_COLOR,
    'grid.alpha': 1.0,
    'legend.facecolor': ms.BG_COLOR,
    'legend.edgecolor': ms.GRID_COLOR,
    'legend.labelcolor': ms.TEXT_COLOR,
    'font.size': 10,
})
ms.reapply_matplotlib_font()  # seaborn.set_theme() pisa la tipografía: se vuelve a fijar Saira
ms.inject_streamlit_font(st)  # para que los gráficos plotly interactivos usen Saira en el navegador


def _finalizar_grafico_mpl(fig, ax, titulo, ylabel_txt, is_percentage, use_log_scale, ax2=None, nota_pie=None):
    """Aplica estilo consistente (oscuro, marca de agua, formato de fechas) a un gráfico Matplotlib/Seaborn.
    ax2, si se pasa, es un eje secundario (twinx) cuyas líneas se suman a la leyenda combinada.
    nota_pie, si se pasa, se imprime como texto envuelto al pie de la figura (para que quede
    incluido al copiar/descargar la imagen, no solo como st.caption en la app)."""
    ax.set_title(titulo, fontsize=15, color=ms.TEXT_COLOR, pad=12)
    ax.set_xlabel('Fecha', fontsize=11)
    ax.set_ylabel(ylabel_txt, fontsize=11)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    fig.autofmt_xdate(rotation=45)
    if is_percentage:
        ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    else:
        if use_log_scale:
            # set_yscale reemplaza los formatters, así que va ANTES de asignar el formatter
            ax.set_yscale('log')
            ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f'{x:,.0f}' if abs(x) >= 100 else f'{x:,.2f}')
        )
    ms.add_watermark_mpl(ax)
    fig.tight_layout()
    handles, labels = ax.get_legend_handles_labels()
    if ax2 is not None:
        handles2, labels2 = ax2.get_legend_handles_labels()
        handles, labels = handles + handles2, labels + labels2

    nota_lineas = []
    if nota_pie:
        # Ancho de wrap calculado a partir del ancho real de la figura (en pulgadas), no un
        # número de caracteres fijo — así el texto usa casi todo el ancho disponible en vez de
        # quedar en una columna angosta con aire desperdiciado a los costados, y de paso ocupa
        # menos líneas (achica el alto reservado para la nota).
        FONT_SIZE_NOTA = 7.5
        ANCHO_CHAR_APROX_IN = FONT_SIZE_NOTA / 72 * 0.52  # ancho promedio de un carácter, en pulgadas
        ancho_disponible_in = fig.get_size_inches()[0] * 0.95  # ~5% de margen a cada lado
        ancho_wrap = max(60, int(ancho_disponible_in / ANCHO_CHAR_APROX_IN))

        notas_individuales = nota_pie if isinstance(nota_pie, (list, tuple)) else [nota_pie]
        for idx_nota, texto_nota in enumerate(notas_individuales):
            if idx_nota > 0:
                nota_lineas.append("")  # línea en blanco entre aclaraciones
            nota_lineas.extend(textwrap.wrap(texto_nota, width=ancho_wrap))

    # Posicionamiento en fracción de FIGURA (no de ejes), apilando de arriba hacia abajo:
    # [ zona de fechas rotadas + "Fecha" ] -> [ leyenda ] -> [ notas ].
    # Al no depender de la altura del axes ni de fórmulas que se retroalimentan entre sí,
    # esto no se rompe si crece la cantidad de notas o de filas de leyenda.
    ALTO_TICKS_XLABEL = 0.17
    ALTO_FILA_LEYENDA = 0.05
    ALTO_LINEA_NOTA = 0.028
    SEP_LEYENDA_NOTA = 0.02
    ESPACIO_INFERIOR_MAX = 0.75  # nunca comerse casi toda la figura

    ncols = min(len(labels), 3) if handles else 0
    filas_leyenda = (-(-len(labels) // ncols)) if handles else 0  # redondeo hacia arriba
    alto_leyenda = filas_leyenda * ALTO_FILA_LEYENDA
    alto_notas = (len(nota_lineas) * ALTO_LINEA_NOTA + SEP_LEYENDA_NOTA) if nota_lineas else 0

    espacio_inferior = min(ALTO_TICKS_XLABEL + alto_leyenda + alto_notas, ESPACIO_INFERIOR_MAX)
    fig.subplots_adjust(bottom=espacio_inferior)

    if handles:
        y_leyenda = espacio_inferior - ALTO_TICKS_XLABEL - alto_leyenda / 2
        ax.legend(
            handles, labels,
            loc='center', bbox_to_anchor=(0.5, y_leyenda), bbox_transform=fig.transFigure,
            ncol=ncols, fontsize=8
        )

    if nota_lineas:
        y_notas_top = espacio_inferior - ALTO_TICKS_XLABEL - alto_leyenda - SEP_LEYENDA_NOTA
        fig.text(
            0.5, y_notas_top, "\n".join(nota_lineas),
            ha='center', va='top', fontsize=7.5, color=ms.TICK_COLOR, wrap=True,
            transform=fig.transFigure
        )


def _construir_notas_aclaratorias(
    is_percentage_mode,
    show_percentage_from_recent,
    show_nominal_ghost,
    algun_ticker_ajustado,
    show_usd_ghost,
    moneda,
    ref_disponible,
    usd_ghost_modo,
    usd_ghost_referencia='MEP',
):
    """Arma la lista de aclaraciones pertinentes a la combinación de modos activa en el
    gráfico (porcentual/absoluto, desde inicio/desde reciente, ghost nominal, ghost de
    dólar MEP o CCL y su submodo). Cada nota es independiente y solo se agrega si la
    combinación la amerita, evitando tanto huecos (modos sin ninguna aclaración) como
    redundancia entre notas. Devuelve una lista de tuplas (emoji, texto)."""
    notas = []
    etiqueta_ref = f'USD {usd_ghost_referencia}'

    if is_percentage_mode:
        if show_nominal_ghost and algun_ticker_ajustado:
            notas.append((
                "ℹ️",
                "La línea 'Nominal (%)' es la variación del precio de mercado sin ajustar por "
                "inflación; la diferencia con la línea 'reales (%)' es el efecto de la "
                "inflación acumulada en el período."
            ))
        elif algun_ticker_ajustado:
            notas.append((
                "ℹ️",
                "La línea 'reales (%)' está calculada sobre el precio ajustado por inflación "
                "(poder adquisitivo de la fecha más reciente del gráfico), no sobre el precio "
                "nominal de mercado."
            ))
        if show_percentage_from_recent:
            notas.append((
                "ℹ️",
                "El 0% está fijado en la fecha más reciente del gráfico: cada punto muestra el "
                "retorno acumulado desde esa fecha hasta hoy, calculado \"hacia atrás\" (no es "
                "una serie que arranca en el inicio)."
            ))
        if show_usd_ghost and moneda == 'ARS' and ref_disponible:
            notas.append((
                "ℹ️",
                f"La brecha entre la línea en ARS reales y la línea en {etiqueta_ref} reales es "
                f"la ganancia/pérdida real en dólares {usd_ghost_referencia} por encima (o por "
                "debajo) del ajuste por inflación argentina — no son dos mediciones del mismo "
                "concepto."
            ))
    else:
        if show_nominal_ghost and algun_ticker_ajustado:
            notas.append((
                "ℹ️",
                "La línea punteada 'Nominal' es el precio de mercado sin ajustar por inflación; "
                "la diferencia con la línea sólida ajustada es el efecto de la inflación "
                "acumulada."
            ))
        elif algun_ticker_ajustado:
            notas.append((
                "ℹ️",
                "El precio graficado está ajustado por inflación: expresa cada valor histórico "
                "en poder adquisitivo de la fecha más reciente del gráfico, no el precio "
                "nominal de mercado de cada día."
            ))
        if show_usd_ghost and moneda == 'ARS' and ref_disponible:
            if usd_ghost_modo == 'rebasado':
                notas.append((
                    "ℹ️",
                    f"La línea de {etiqueta_ref} arranca en el mismo valor que el precio "
                    "ajustado del ticker en la fecha de inicio y comparte el mismo eje. La "
                    f"brecha que se abre a partir de ahí es la ganancia/pérdida real en dólares "
                    f"{usd_ghost_referencia} — no representa el precio real en USD."
                ))
            else:
                notas.append((
                    "⚠️",
                    f"La línea de {etiqueta_ref} usa un eje derecho independiente, con su "
                    "propia escala automática. Un cruce o acercamiento entre las líneas no "
                    "implica igualdad de valor: para comparar rendimientos relativos, usá la "
                    "opción \"Rebasado al precio inicial\"."
                ))

    return notas


def graficar_mep_vs_ccl(
    daily_mep_serie,
    daily_ccl_serie,
    plot_start_date,
    plot_end_date,
    en_terminos_reales=False,
    daily_us_cpi_serie=None,
):
    """
    Grafica MEP y CCL directamente entre sí (Plotly), sin pasar por ningún ticker.
    A diferencia del ghost de USD sobre un ticker, acá ambas series están en la MISMA
    unidad (pesos por dólar), así que compararlas en un único eje es directamente válido
    -- no hace falta rebasar ni usar un eje secundario. También calcula y muestra la
    brecha CCL/MEP (%), el indicador que habitualmente se sigue en medios financieros.
    """
    if daily_mep_serie is None or daily_mep_serie.empty or daily_ccl_serie is None or daily_ccl_serie.empty:
        st.warning("No hay datos suficientes de MEP y/o CCL para graficar la comparación.")
        return

    inicio = pd.Timestamp(plot_start_date)
    fin = pd.Timestamp(plot_end_date)
    rango = pd.date_range(inicio, fin, freq='D')

    mep = daily_mep_serie.reindex(rango).ffill()
    ccl = daily_ccl_serie.reindex(rango).ffill()

    etiqueta = 'USD (reales)' if en_terminos_reales else 'USD'
    if en_terminos_reales and daily_us_cpi_serie is not None and not daily_us_cpi_serie.empty:
        us_cpi_alineado = daily_us_cpi_serie.reindex(rango).ffill().bfill()
        if us_cpi_alineado.notna().any():
            last_us_cpi = us_cpi_alineado.iloc[-1]
            mep = mep * (last_us_cpi / us_cpi_alineado)
            ccl = ccl * (last_us_cpi / us_cpi_alineado)

    brecha = (ccl / mep - 1) * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rango, y=mep, mode='lines', name=f'MEP (ARS por {etiqueta})',
        line=dict(color='#00CED1', width=1.6),
        hovertemplate='Fecha: %{x|%Y-%m-%d}<br>MEP: %{y:.2f}<extra></extra>'
    ))
    fig.add_trace(go.Scatter(
        x=rango, y=ccl, mode='lines', name=f'CCL (ARS por {etiqueta})',
        line=dict(color='#FFA500', width=1.6),
        hovertemplate='Fecha: %{x|%Y-%m-%d}<br>CCL: %{y:.2f}<extra></extra>'
    ))
    fig.add_trace(go.Scatter(
        x=rango, y=brecha, mode='lines', name='Brecha CCL/MEP (%)',
        line=dict(color='#FF6B6B', width=1.2, dash='dot'),
        yaxis='y2', opacity=0.8,
        hovertemplate='Fecha: %{x|%Y-%m-%d}<br>Brecha: %{y:.2f}%<extra></extra>'
    ))

    titulo = f'MEP vs. CCL {"(dólares reales)" if en_terminos_reales else ""}'.strip()
    # plot_style ya trae su propia 'yaxis2' (pensada para % en formato 0-1, ".2%"); acá la
    # brecha ya viene multiplicada por 100, así que la mezclamos en vez de pasarla dos veces
    # (eso es lo que tiraba el TypeError: yaxis2 repetido entre el kwarg explícito y **plot_style).
    yaxis2_style = {
        **plot_style.get('yaxis2', {}),
        'title': dict(text='Brecha CCL/MEP (%)', font=dict(size=14, color='#FF6B6B')),
        'overlaying': 'y', 'side': 'right', 'showgrid': False,
        'tickformat': '.2f', 'ticksuffix': '%', 'color': '#FF6B6B',
    }
    plot_style_resto = {k: v for k, v in plot_style.items() if k != 'yaxis2'}
    fig.update_layout(
        title=dict(text=titulo, font=dict(size=20, color=ms.TEXT_COLOR)),
        xaxis_title=dict(text='Fecha', font=dict(size=14, color=ms.TEXT_COLOR)),
        yaxis_title=dict(text=f'ARS por {etiqueta}', font=dict(size=14, color=ms.TEXT_COLOR)),
        yaxis2=yaxis2_style,
        **plot_style_resto
    )
    st.plotly_chart(fig, use_container_width=True)

    nota_mep_ccl = (
        "MEP y CCL están en la misma unidad (pesos por dólar), así que compararlos "
        "directamente en un eje es válido — no es el mismo caso que comparar un ticker "
        "en pesos contra el dólar. La brecha (línea punteada, eje derecho) es la prima "
        "porcentual del CCL sobre el MEP: cuanto más alta, más caro sale sacar los dólares "
        "del sistema financiero argentino en vez de quedarse con ellos acá adentro."
    )
    st.caption(f"ℹ️ {nota_mep_ccl}")

    # --- Versión Matplotlib (para que la nota y el gráfico queden embebidos si se descarga
    # o copia la imagen, igual que en graficar_activos_ajustados) ---
    fig_mpl, ax_mpl = plt.subplots(figsize=(11, 5.5))
    ax_mpl.plot(rango, mep, color='#00CED1', linewidth=1.6, label=f'MEP (ARS por {etiqueta})')
    ax_mpl.plot(rango, ccl, color='#FFA500', linewidth=1.6, label=f'CCL (ARS por {etiqueta})')

    ax_mpl2 = ax_mpl.twinx()
    ax_mpl2.plot(
        rango, brecha, color='#FF6B6B', linewidth=1.2, linestyle=':', alpha=0.85,
        label='Brecha CCL/MEP (%)'
    )
    ax_mpl2.set_ylabel('Brecha CCL/MEP (%)', color='#FF6B6B')
    ax_mpl2.tick_params(axis='y', colors='#FF6B6B')
    ax_mpl2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:.1f}%'))
    ax_mpl2.grid(False)

    _finalizar_grafico_mpl(
        fig_mpl, ax_mpl, titulo, f'ARS por {etiqueta}', False, False,
        ax2=ax_mpl2, nota_pie=[nota_mep_ccl]
    )
    st.pyplot(fig_mpl)
    plt.close(fig_mpl)


def add_marker_lines(fig, items, color, y_top, name, dash="dot"):
    """
    Dibuja líneas verticales SIN texto fijo (evita el amontonamiento cuando hay
    muchos eventos/splits cercanos) y agrega un marcador con la info solo al
    pasar el mouse (hover) sobre el punto, ubicado cerca del techo de la serie.
    `items` es una lista de tuplas (fecha_datetime, texto_descripcion).
    """
    if not items:
        return
    for dt, _ in items:
        fig.add_vline(x=dt.timestamp() * 1000, line=dict(color=color, width=1, dash=dash))
    fig.add_trace(
        go.Scatter(
            x=[dt for dt, _ in items],
            y=[y_top] * len(items),
            mode='markers',
            marker=dict(symbol='triangle-down', size=9, color=color, line=dict(width=1, color='black')),
            hovertext=[f"{texto}<br>{dt.strftime('%Y-%m-%d')}" for dt, texto in items],
            hoverinfo='text',
            name=name,
            showlegend=False,
        )
    )


def graficar_activos_ajustados(
    tickers_input,
    sma_period,
    plot_start_date,
    daily_cpi_serie,
    data_source,
    moneda,
    is_percentage_mode,
    show_percentage_from_recent,
    use_log_scale,
    show_nominal_ghost,
    siempre_ajustar=False,
    force_inflation=False,
    plot_end_date=None,
    sma_line_width=1.0,
    data_line_width=1.5,
    show_usd_ghost=False,
    metodo_cupones='limpio',
    daily_us_cpi_serie=None,
    usd_en_terminos_reales=False,
    usd_ghost_modo='absoluto',
    usd_ghost_referencia='MEP',
):
    """
    Descarga, ajusta por inflación y grafica (Plotly + Matplotlib/Seaborn) una lista de tickers.
    moneda: 'ARS' o 'USD', usado solo para etiquetas/hovers.
    siempre_ajustar=True implica que se ajusta siempre por inflación (pestaña EEUU).
    force_inflation solo aplica cuando siempre_ajustar=False (pestaña Argentina).
    show_nominal_ghost agrega, por ticker, una línea punteada "fantasma" con el valor nominal
    (sin ajustar por inflación), tanto en modo absoluto como en modo porcentual.
    show_usd_ghost agrega, por ticker, una línea "fantasma" con el precio convertido a USD,
    según el dólar elegido en usd_ghost_referencia ('MEP' o 'CCL').
    En modo porcentual siempre se expresa como variación % en el mismo eje que el ticker.
    En modo absoluto, usd_ghost_modo decide cómo se muestra:
      - 'absoluto': precio en USD tal cual, en un eje Y secundario independiente
        (ojo: al autoescalarse cada eje por separado, un cruce entre líneas no implica
        igualdad de valor real).
      - 'rebasado': la serie en USD se reescala para arrancar en el mismo valor que el precio
        ajustado del ticker en la primera fecha visible, y se grafica en el MISMO eje (y1).
        Así, la distancia/pendiente entre ambas líneas sí es interpretable económicamente:
        muestra si el activo le ganó o le perdió al dólar elegido desde el inicio del período.
    plot_end_date permite fijar la fecha final del rango (por defecto, la fecha actual /
    el último dato de IPC disponible, igual que antes).
    Devuelve (stock_data_dict_nominal, stock_data_dict_adjusted, ticker_var_map).
    """
    tickers = [ticker.strip().upper() for ticker in tickers_input.split(',')]
    fig = go.Figure()
    fig_mpl, ax_mpl = plt.subplots(figsize=(11, 5.5))
    ax_mpl2 = None

    # Serie/etiqueta/color de la referencia de dólar elegida para el ghost (MEP o CCL).
    # Se resuelve una sola vez acá y se reutiliza en los dos bloques (modo % y modo absoluto)
    # y en el título del eje secundario, para no repetir la lógica de selección.
    daily_usd_ref = daily_mep if usd_ghost_referencia == 'MEP' else daily_ccl
    USD_GHOST_COLOR = '#00CED1' if usd_ghost_referencia == 'MEP' else '#FFA500'  # turquesa / naranja

    ticker_var_map = {ticker: ticker.replace('.', '_') for ticker in tickers}
    stock_data_dict_nominal = {}
    stock_data_dict_adjusted = {}
    algun_ticker_ajustado = False

    if plot_end_date is None:
        end_date = daily_cpi_serie.index.max().date() + timedelta(days=1)
    else:
        end_date = plot_end_date + timedelta(days=1)

    for i, ticker in enumerate(tickers):
        try:
            stock_data = descargar_datos(ticker, plot_start_date, end_date, data_source)

            if stock_data.empty:
                st.error(f"No se encontraron datos para el ticker {ticker}.")
                continue

            if 'Date' in stock_data.columns:
                stock_data.set_index('Date', inplace=True)
            stock_data.index = pd.to_datetime(stock_data.index)
            if stock_data.index.tz is not None:
                stock_data.index = stock_data.index.tz_localize(None)

            if data_source in ['IOL (Invertir Online)', 'ByMA Data']:
                if len(stock_data.columns) == 1:
                    stock_data = stock_data.rename(columns={stock_data.columns[0]: 'Close'})

            stock_data.index = stock_data.index.tz_localize(None)
            stock_data.index = stock_data.index.normalize()

            stock_data = ajustar_precios_por_splits(stock_data, ticker)
            stock_data = ajustar_precios_por_cupones(stock_data, ticker, cashflows_bonos, daily_mep, metodo=metodo_cupones)

            if siempre_ajustar:
                needs_inflation_adjustment = True
            else:
                needs_inflation_adjustment = force_inflation or (
                    (data_source == 'YFinance' and (ticker.endswith('.BA') or ticker == '^MERV')) or
                    (data_source != 'YFinance')
                )

            if needs_inflation_adjustment:
                algun_ticker_ajustado = True

            if needs_inflation_adjustment and not stock_data.empty:
                daily_cpi_clean = daily_cpi_serie.copy()
                daily_cpi_clean.index = pd.to_datetime(daily_cpi_clean.index).normalize()
                stock_data = pd.merge(
                    stock_data, daily_cpi_clean,
                    left_index=True, right_index=True, how='left'
                )
                stock_data['Cumulative_Inflation'] = stock_data['Cumulative_Inflation'].ffill().bfill()
                if not stock_data.empty:
                    last_cpi = stock_data['Cumulative_Inflation'].iloc[-1]
                    stock_data['Inflation_Adjusted_Close'] = stock_data['Close'] * (
                        last_cpi / stock_data['Cumulative_Inflation']
                    )
                else:
                    stock_data['Inflation_Adjusted_Close'] = stock_data['Close']
            else:
                stock_data['Inflation_Adjusted_Close'] = stock_data['Close']

            # --- DEBUG temporal: comparar Close vs Inflation_Adjusted_Close
            # justo antes/después de cada fecha ex-cupón detectada ---
            ticker_csv_debug = _resolver_ticker_bono(ticker, cashflows_bonos) if not cashflows_bonos.empty else None
            if ticker_csv_debug is not None:
                pagos_debug = cashflows_bonos[cashflows_bonos['Bono'] == ticker_csv_debug].sort_values('Fecha')
                filas_debug = []
                for _, pago_d in pagos_debug.iterrows():
                    fecha_pago_d = pd.Timestamp(pago_d['Fecha'])
                    if fecha_pago_d > stock_data.index.max():
                        continue
                    dias_prev_d = stock_data.index[stock_data.index < fecha_pago_d]
                    if dias_prev_d.empty:
                        continue
                    fecha_ex_d = dias_prev_d.max()
                    dias_prev_ex_d = stock_data.index[stock_data.index < fecha_ex_d]
                    if dias_prev_ex_d.empty:
                        continue
                    fecha_prev_d = dias_prev_ex_d.max()
                    filas_debug.append({
                        'fecha_prev': fecha_prev_d.date(),
                        'Close_prev': stock_data.loc[fecha_prev_d, 'Close'],
                        'InflAdj_prev': stock_data.loc[fecha_prev_d, 'Inflation_Adjusted_Close'],
                        'fecha_ex': fecha_ex_d.date(),
                        'Close_ex': stock_data.loc[fecha_ex_d, 'Close'],
                        'InflAdj_ex': stock_data.loc[fecha_ex_d, 'Inflation_Adjusted_Close'],
                    })
                if filas_debug:
                    st.caption(f"🔎 DEBUG {ticker}: comparación Close / Inflation_Adjusted_Close alrededor de cada ex-cupón")
                    st.dataframe(pd.DataFrame(filas_debug))
            # --- FIN DEBUG temporal ---

            if stock_data.empty:
                st.error(f"No hay datos suficientes para procesar {ticker}.")
                continue

            var_name = ticker_var_map[ticker]
            stock_data_dict_nominal[var_name] = stock_data['Close']
            stock_data_dict_adjusted[var_name] = stock_data['Inflation_Adjusted_Close']

            display_name = f'{ticker[:10]}...' if len(ticker) > 10 else ticker
            color = colors[i % len(colors)]

            if is_percentage_mode:
                if show_percentage_from_recent and len(stock_data) > 0:
                    pct_change = ((stock_data['Inflation_Adjusted_Close'].iloc[-1] /
                                   stock_data['Inflation_Adjusted_Close']) - 1) * 100
                    pct_change = pct_change.clip(lower=-100)
                else:
                    pct_change = (stock_data['Inflation_Adjusted_Close'] /
                                  stock_data['Inflation_Adjusted_Close'].iloc[0] - 1) * 100

                fig.add_trace(
                    go.Scatter(
                        x=stock_data.index, y=pct_change, mode='lines',
                        name=f'{display_name} — ARS reales (%)',
                        line=dict(color=color, width=data_line_width), yaxis='y1',
                        hovertemplate='Fecha: %{x|%Y-%m-%d}<br>Variación (ARS reales): %{y:.2f}%<extra></extra>'
                    )
                )
                fig.add_shape(
                    type="line", x0=stock_data.index.min(), x1=stock_data.index.max(),
                    y0=0, y1=0, line=dict(color="rgba(255, 0, 0, 0.5)", width=1, dash="dash"),
                    xref="x", yref="y1"
                )
                ax_mpl.plot(stock_data.index, pct_change, color=color, linewidth=data_line_width, label=f'{display_name} — ARS reales (%)')
                ax_mpl.axhline(0, color='red', linewidth=1, linestyle='--', alpha=0.5)

                if show_nominal_ghost:
                    if show_percentage_from_recent and len(stock_data) > 0:
                        pct_change_nom = ((stock_data['Close'].iloc[-1] / stock_data['Close']) - 1) * 100
                        pct_change_nom = pct_change_nom.clip(lower=-100)
                    else:
                        pct_change_nom = (stock_data['Close'] / stock_data['Close'].iloc[0] - 1) * 100

                    fig.add_trace(
                        go.Scatter(
                            x=stock_data.index, y=pct_change_nom, mode='lines',
                            name=f'{display_name} Nominal (%)',
                            line=dict(color=color, width=1, dash='dot'), yaxis='y1', opacity=0.55,
                            hovertemplate='Fecha: %{x|%Y-%m-%d}<br>Variación nominal: %{y:.2f}%<extra></extra>'
                        )
                    )
                    ax_mpl.plot(
                        stock_data.index, pct_change_nom, color=color, linewidth=1,
                        linestyle=':', alpha=0.55, label=f'{display_name} Nominal (%)'
                    )

                if show_usd_ghost and moneda == 'ARS' and daily_usd_ref is not None and not daily_usd_ref.empty:
                    ref_alineada_pct = daily_usd_ref.reindex(stock_data.index).ffill()
                    if ref_alineada_pct.notna().any():
                        close_ref_pct = stock_data['Close'] / ref_alineada_pct
                        etiqueta_ref_pct = f'USD {usd_ghost_referencia}'
                        if usd_en_terminos_reales and daily_us_cpi_serie is not None and not daily_us_cpi_serie.empty:
                            us_cpi_alineado_pct = daily_us_cpi_serie.reindex(stock_data.index).ffill().bfill()
                            if us_cpi_alineado_pct.notna().any():
                                last_us_cpi_pct = us_cpi_alineado_pct.iloc[-1]
                                close_ref_pct = close_ref_pct * (last_us_cpi_pct / us_cpi_alineado_pct)
                                etiqueta_ref_pct = f'USD {usd_ghost_referencia} real'

                        if show_percentage_from_recent and len(stock_data) > 0:
                            pct_change_ref = ((close_ref_pct.iloc[-1] / close_ref_pct) - 1) * 100
                            pct_change_ref = pct_change_ref.clip(lower=-100)
                        else:
                            pct_change_ref = (close_ref_pct / close_ref_pct.iloc[0] - 1) * 100

                        etiqueta_ref_legend = f'USD {usd_ghost_referencia} reales' if etiqueta_ref_pct.endswith('real') else f'USD {usd_ghost_referencia}'
                        fig.add_trace(
                            go.Scatter(
                                x=stock_data.index, y=pct_change_ref, mode='lines',
                                name=f'{display_name} — {etiqueta_ref_legend} (%)',
                                line=dict(color=USD_GHOST_COLOR, width=1.3, dash='dashdot'),
                                yaxis='y1', opacity=0.75,
                                hovertemplate=f'Fecha: %{{x|%Y-%m-%d}}<br>Variación ({etiqueta_ref_legend}): %{{y:.2f}}%<extra></extra>'
                            )
                        )
                        ax_mpl.plot(
                            stock_data.index, pct_change_ref, color=USD_GHOST_COLOR, linewidth=1.3,
                            linestyle='-.', alpha=0.75, label=f'{display_name} — {etiqueta_ref_legend} (%)'
                        )


            else:
                fig.add_trace(
                    go.Scatter(
                        x=stock_data.index, y=stock_data['Inflation_Adjusted_Close'], mode='lines',
                        name=f'{display_name} (Ajustado por Inflación)', line=dict(color=color, width=data_line_width), yaxis='y1',
                        hovertemplate=f'Fecha: %{{x|%Y-%m-%d}}<br>Precio: %{{y:.2f}} {moneda}<extra></extra>'
                    )
                )
                avg_price = stock_data['Inflation_Adjusted_Close'].mean()
                fig.add_trace(
                    go.Scatter(
                        x=stock_data.index, y=[avg_price] * len(stock_data), mode='lines',
                        name=f'{display_name} Promedio (Ajustado)', line=dict(color=color, width=0.8, dash='dot'), yaxis='y1',
                        hovertemplate=f'Fecha: %{{x|%Y-%m-%d}}<br>Promedio: %{{y:.2f}} {moneda}<extra></extra>'
                    )
                )
                ax_mpl.plot(
                    stock_data.index, stock_data['Inflation_Adjusted_Close'],
                    color=color, linewidth=data_line_width, label=f'{display_name} (Ajustado por Inflación)'
                )
                ax_mpl.axhline(avg_price, color=color, linewidth=0.8, linestyle=':', alpha=0.8)

                if show_nominal_ghost:
                    fig.add_trace(
                        go.Scatter(
                            x=stock_data.index, y=stock_data['Close'], mode='lines',
                            name=f'{display_name} Nominal', line=dict(color=color, width=1, dash='dot'),
                            yaxis='y1', opacity=0.5,
                            hovertemplate=f'Fecha: %{{x|%Y-%m-%d}}<br>Nominal: %{{y:.2f}} {moneda}<extra></extra>'
                        )
                    )
                    ax_mpl.plot(
                        stock_data.index, stock_data['Close'], color=color, linewidth=1,
                        linestyle=':', alpha=0.5, label=f'{display_name} Nominal'
                    )

                if show_usd_ghost and moneda == 'ARS' and daily_usd_ref is not None and not daily_usd_ref.empty:
                    ref_alineada = daily_usd_ref.reindex(stock_data.index).ffill()
                    if ref_alineada.notna().any():
                        stock_data['Close_USD_ref'] = stock_data['Close'] / ref_alineada

                        etiqueta_ref = f'USD {usd_ghost_referencia}'
                        if usd_en_terminos_reales and daily_us_cpi_serie is not None and not daily_us_cpi_serie.empty:
                            us_cpi_alineado = daily_us_cpi_serie.reindex(stock_data.index).ffill().bfill()
                            if us_cpi_alineado.notna().any():
                                last_us_cpi = us_cpi_alineado.iloc[-1]
                                stock_data['Close_USD_ref'] = stock_data['Close_USD_ref'] * (last_us_cpi / us_cpi_alineado)
                                etiqueta_ref = f'USD {usd_ghost_referencia} real'

                        serie_ref_plot = None
                        yaxis_ref = 'y2'
                        nombre_ref = f'{display_name} ({etiqueta_ref})'
                        hover_ref = f'Fecha: %{{x|%Y-%m-%d}}<br>{etiqueta_ref}: %{{y:.2f}}<extra></extra>'

                        if usd_ghost_modo == 'rebasado':
                            base_ticker = stock_data['Inflation_Adjusted_Close'].iloc[0]
                            base_ref = stock_data['Close_USD_ref'].iloc[0]
                            if pd.notna(base_ticker) and pd.notna(base_ref) and base_ref != 0:
                                serie_ref_plot = stock_data['Close_USD_ref'] * (base_ticker / base_ref)
                                yaxis_ref = 'y1'
                                nombre_ref = f'{display_name} ({etiqueta_ref}, rebasado)'
                                hover_ref = (
                                    f'Fecha: %{{x|%Y-%m-%d}}<br>{etiqueta_ref} '
                                    f'(rebasado al precio inicial): %{{y:.2f}} {moneda}<extra></extra>'
                                )
                            # si no se puede rebasar (falta dato base), no se grafica esta línea
                        else:
                            serie_ref_plot = stock_data['Close_USD_ref']

                        if serie_ref_plot is not None:
                            fig.add_trace(
                                go.Scatter(
                                    x=stock_data.index, y=serie_ref_plot, mode='lines',
                                    name=nombre_ref,
                                    line=dict(color=USD_GHOST_COLOR, width=1.3, dash='dashdot'),
                                    yaxis=yaxis_ref, opacity=0.75,
                                    hovertemplate=hover_ref
                                )
                            )
                            if yaxis_ref == 'y2':
                                if ax_mpl2 is None:
                                    ax_mpl2 = ax_mpl.twinx()
                                    ax_mpl2.set_ylabel(f'Precio en {etiqueta_ref}', color=USD_GHOST_COLOR)
                                    ax_mpl2.tick_params(axis='y', colors=USD_GHOST_COLOR)
                                    ax_mpl2.grid(True, color=USD_GHOST_COLOR, alpha=0.15, linewidth=0.7)
                                ax_mpl2.plot(
                                    stock_data.index, serie_ref_plot, color=USD_GHOST_COLOR, linewidth=1.3,
                                    linestyle='-.', alpha=0.75, label=nombre_ref
                                )
                            else:
                                ax_mpl.plot(
                                    stock_data.index, serie_ref_plot, color=USD_GHOST_COLOR, linewidth=1.3,
                                    linestyle='-.', alpha=0.75, label=nombre_ref
                                )


            if i == 0 and len(stock_data) > 0:
                stock_data['SMA'] = stock_data['Inflation_Adjusted_Close'].rolling(window=sma_period).mean()
                fig.add_trace(
                    go.Scatter(
                        x=stock_data.index, y=stock_data['SMA'], mode='lines', name=f'{display_name} SMA (Ajustado)',
                        line=dict(color='orange', width=sma_line_width), yaxis='y1',
                        hovertemplate=f'Fecha: %{{x|%Y-%m-%d}}<br>SMA: %{{y:.2f}} {moneda}<extra></extra>'
                    )
                )

            y_top_ticker = (pct_change.max() if is_percentage_mode else stock_data['Inflation_Adjusted_Close'].max())

            splits_ticker = [
                (datetime.combine(s["date"], datetime.min.time()), f"Split {s['ratio']}:1")
                for s in st.session_state.custom_splits if s["ticker"] == ticker
            ]
            for dt, _ in splits_ticker:
                ax_mpl.axvline(dt, color='white', linewidth=1, linestyle='--', alpha=0.7)
            add_marker_lines(fig, splits_ticker, "white", y_top_ticker, f'{display_name} Splits', dash="dash")

            eventos_ticker = [
                (datetime.combine(e["date"], datetime.min.time()), e["description"])
                for e in st.session_state.custom_events if e["ticker"] == ticker
            ]
            for dt, _ in eventos_ticker:
                ax_mpl.axvline(dt, color='yellow', linewidth=1, linestyle=':', alpha=0.7)
            add_marker_lines(fig, eventos_ticker, "yellow", y_top_ticker, f'{display_name} Eventos')

        except Exception as e:
            st.error(f"Error procesando {ticker}: {e}")
            logger.error(f"Error processing {ticker}: {e}")
            continue

    fig.add_annotation(
        text=ms.WATERMARK_TEXT, xref="paper", yref="paper", x=0.5, y=0.5,
        showarrow=False, font=dict(size=42, color=ms.PLOTLY_WATERMARK), textangle=-30
    )

    tickers_titulo = ', '.join(tickers) if len(tickers) <= 3 else f"{len(tickers)} tickers"
    titulo_base = f'Precios Históricos Ajustados por Inflación ({moneda}) - {tickers_titulo}'
    if metodo_cupones == 'retorno_total':
        titulo_base += ' [Bonos: retorno total, cupones reinvertidos]'
    titulo = titulo_base if not is_percentage_mode else f'{titulo_base} (%)'
    ylabel = f'Precio de Cierre Ajustado ({moneda})' if not is_percentage_mode else 'Variación Porcentual (%)'

    fig.update_layout(
        title=dict(text=titulo, font=dict(size=20, color=ms.TEXT_COLOR)),
        xaxis_title=dict(text='Fecha', font=dict(size=14, color=ms.TEXT_COLOR)),
        yaxis_title=dict(text=ylabel, font=dict(size=14, color=ms.TEXT_COLOR)),
        **plot_style
    )
    fig.update_yaxes(
        type='log' if use_log_scale else 'linear',
        tickformat=',.2f',
        ticksuffix='' if not is_percentage_mode else '%'
    )
    if show_usd_ghost and not is_percentage_mode and usd_ghost_modo == 'absoluto':
        titulo_eje_ref = f'Precio en USD {usd_ghost_referencia} real' if (usd_en_terminos_reales and daily_us_cpi_serie is not None) else f'Precio en USD ({usd_ghost_referencia})'
        grid_rgba = 'rgba(0, 206, 209, 0.15)' if usd_ghost_referencia == 'MEP' else 'rgba(255, 165, 0, 0.15)'
        fig.update_layout(
            yaxis2=dict(
                title=dict(text=titulo_eje_ref, font=dict(size=14, color=USD_GHOST_COLOR)),
                overlaying='y', side='right', showgrid=True,
                gridcolor=grid_rgba, gridwidth=1,
                tickformat=',.2f', color=USD_GHOST_COLOR,
            )
        )

    st.plotly_chart(fig, use_container_width=True)

    ref_disponible = daily_usd_ref is not None and not daily_usd_ref.empty
    notas = _construir_notas_aclaratorias(
        is_percentage_mode=is_percentage_mode,
        show_percentage_from_recent=show_percentage_from_recent,
        show_nominal_ghost=show_nominal_ghost,
        algun_ticker_ajustado=algun_ticker_ajustado,
        show_usd_ghost=show_usd_ghost,
        moneda=moneda,
        ref_disponible=ref_disponible,
        usd_ghost_modo=usd_ghost_modo,
        usd_ghost_referencia=usd_ghost_referencia,
    )
    for emoji_nota, texto_nota in notas:
        st.caption(f"{emoji_nota} {texto_nota}")

    _finalizar_grafico_mpl(
        fig_mpl, ax_mpl, titulo, ylabel, is_percentage_mode, use_log_scale,
        ax2=ax_mpl2, nota_pie=[texto for _, texto in notas] if notas else None
    )
    st.pyplot(fig_mpl)
    plt.close(fig_mpl)

    return stock_data_dict_nominal, stock_data_dict_adjusted, ticker_var_map

# ------------------------------
# Diccionario de tickers y sus divisores
splits = {
    'ADGO.BA': {'ratio': 1, 'date': datetime(2024, 1, 23)},
    'ADBE.BA': {'ratio': 2, 'date': datetime(2024, 1, 23)},
    'AEM.BA': {'ratio': 2, 'date': datetime(2024, 1, 23)},
    'AMGN.BA': {'ratio': 3, 'date': datetime(2024, 1, 23)},
    'AAPL.BA': {'ratio': 2, 'date': datetime(2024, 1, 23)},
    'BAC.BA': {'ratio': 2, 'date': datetime(2024, 1, 23)},
    'GOLD.BA': {'ratio': 2, 'date': datetime(2024, 1, 23)},
    'BIOX.BA': {'ratio': 2, 'date': datetime(2024, 1, 23)},
    'CVX.BA': {'ratio': 2, 'date': datetime(2024, 1, 23)},
    'LLY.BA': {'ratio': 7, 'date': datetime(2024, 1, 23)},
    'XOM.BA': {'ratio': 2, 'date': datetime(2024, 1, 23)},
    'FSLR.BA': {'ratio': 6, 'date': datetime(2024, 1, 23)},
    'IBM.BA': {'ratio': 3, 'date': datetime(2024, 1, 23)},
    'JD.BA': {'ratio': 2, 'date': datetime(2024, 1, 23)},
    'JPM.BA': {'ratio': 3, 'date': datetime(2024, 1, 23)},
    'MELI.BA': {'ratio': 2, 'date': datetime(2024, 1, 23)},
    'NFLX.BA': {'ratio': 3, 'date': datetime(2024, 1, 23)},
    'PEP.BA': {'ratio': 3, 'date': datetime(2024, 1, 23)},
    'PFE.BA': {'ratio': 2, 'date': datetime(2024, 1, 23)},
    'PG.BA': {'ratio': 3, 'date': datetime(2024, 1, 23)},
    'RIO.BA': {'ratio': 2, 'date': datetime(2024, 1, 23)},
    'SONY.BA': {'ratio': 2, 'date': datetime(2024, 1, 23)},
    'SBUX.BA': {'ratio': 3, 'date': datetime(2024, 1, 23)},
    'TXR.BA': {'ratio': 2, 'date': datetime(2024, 1, 23)},
    'BA.BA': {'ratio': 4, 'date': datetime(2024, 1, 23)},
    'TM.BA': {'ratio': 3, 'date': datetime(2024, 1, 23)},
    'VZ.BA': {'ratio': 2, 'date': datetime(2024, 1, 23)},
    'VIST.BA': {'ratio': 3, 'date': datetime(2024, 1, 23)},
    'WMT.BA': {'ratio': 3, 'date': datetime(2024, 1, 23)},
    'AGRO.BA': [
        {'ratio': 5.71, 'date': datetime(2023, 11, 2), 'type': 'divide'},
        {'ratio': 2.1, 'date': datetime(2023, 11, 6), 'type': 'multiply'},
    ],
    'ECOG.BA': {'ratio': 10, 'date': datetime(2025, 8, 18)},
}

# --- Redenominaciones de la moneda argentina (fechas fijas, históricas) ---
redenominations = [
    (datetime(1970, 1, 1), 2, 'Peso Ley 18.188'),
    (datetime(1983, 6, 1), 4, 'Peso Argentino'),
    (datetime(1985, 6, 15), 3, 'Austral'),
    (datetime(1992, 1, 1), 4, 'Peso'),
]

def get_currency(fecha):
    for change_date, _, currency in reversed(redenominations):
        if fecha >= change_date:
            return currency
    return 'Peso Moneda Nacional'

def to_current_peso(amount, fecha):
    """Convierte un monto de la moneda vigente en `fecha` a Pesos actuales
    (solo quita de ceros, sin inflación)."""
    for change_date, zeroes, _ in redenominations:
        if fecha < change_date:
            amount /= 10 ** zeroes
    return amount

def from_current_peso(amount, fecha):
    """Convierte Pesos actuales a la moneda vigente en `fecha` (sin inflación)."""
    for change_date, zeroes, _ in reversed(redenominations):
        if fecha < change_date:
            amount *= 10 ** zeroes
    return amount
# ------------------------------
# Data source functions
@retry(stop_max_attempt_number=3, wait_fixed=5000)
def descargar_datos_yfinance(ticker, start, end):
    try:
        cache_file = f"cache/{ticker}_{start}_{end}.csv"
        os.makedirs("cache", exist_ok=True)
        usar_cache = ticker.upper() != '^MERV'  # ^MERV se empalma después: no cachear el dato crudo (Yahoo lo trae recortado)

        if usar_cache and os.path.exists(cache_file):
            df = pd.read_csv(cache_file, parse_dates=['Date'])
            logger.info(f"Datos cargados desde caché para {ticker}")
            return df

        session = cffi_requests.Session(impersonate="chrome131")
        session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'DNT': '1',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        })

        stock_data = yf.download(ticker, start=start, end=end, progress=False, session=session)

        if stock_data.empty:
            logger.warning(f"No se encontraron datos para el ticker {ticker} en el rango de fechas seleccionado.")
            return pd.DataFrame()

        if isinstance(stock_data.columns, pd.MultiIndex):
            if 'Close' in stock_data.columns.levels[0]:
                close = stock_data['Close']
                if ticker in close.columns:
                    close = close[ticker].to_frame('Close')
                else:
                    close = close.iloc[:, 0].to_frame('Close')
            else:
                logger.error(f"No 'Close' column found for {ticker} in MultiIndex.")
                return pd.DataFrame()
        else:
            if 'Close' in stock_data.columns:
                close = stock_data[['Close']]
            else:
                logger.error(f"No 'Close' column found for {ticker}.")
                return pd.DataFrame()

        if usar_cache:
            close.to_csv(cache_file)
            logger.info(f"Datos guardados en caché para {ticker}")

        return close

    except Exception as e:
        logger.error(f"Error downloading data from yfinance for {ticker}: {e}")
        return pd.DataFrame()

def descargar_datos_analisistecnico(ticker, start_date, end_date):
    try:
        from_timestamp = int(datetime.combine(start_date, datetime.min.time()).timestamp())
        to_timestamp = int(datetime.combine(end_date, datetime.max.time()).timestamp())

        cookies = {
            'ChyrpSession': '0e2b2109d60de6da45154b542afb5768',
            'i18next': 'es',
            'PHPSESSID': '5b8da4e0d96ab5149f4973232931f033',
        }

        headers = {
            'accept': '*/*',
            'content-type': 'text/plain',
            'dnt': '1',
            'referer': 'https://analisistecnico.com.ar/',
            'user-agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
        }

        symbol = ticker.replace('.BA', '')

        params = {
            'symbol': symbol,
            'resolution': 'D',
            'from': str(from_timestamp),
            'to': str(to_timestamp),
        }

        response = requests.get(
            'https://analisistecnico.com.ar/services/datafeed/history',
            params=params,
            cookies=cookies,
            headers=headers,
        )

        if response.status_code == 200:
            data = response.json()
            df = pd.DataFrame({
                'Date': pd.to_datetime(data['t'], unit='s'),
                'Close': data['c']
            })
            df = df.sort_values('Date').drop_duplicates(subset=['Date'])
            df.set_index('Date', inplace=True)
            return df
        else:
            logger.error(f"Error fetching data for {ticker}: Status code {response.status_code}")
            return pd.DataFrame()

    except Exception as e:
        logger.error(f"Error downloading data from analisistecnico for {ticker}: {e}")
        return pd.DataFrame()

def descargar_datos_iol(ticker, start_date, end_date):
    try:
        from_timestamp = int(datetime.combine(start_date, datetime.min.time()).timestamp())
        to_timestamp = int(datetime.combine(end_date, datetime.max.time()).timestamp())

        cookies = {
            'intencionApertura': '0',
            '__RequestVerificationToken': 'DTGdEz0miQYq1kY8y4XItWgHI9HrWQwXms6xnwndhugh0_zJxYQvnLiJxNk4b14NmVEmYGhdfSCCh8wuR0ZhVQ-oJzo1',
            'isLogged': '1',
            'uid': '1107644',
        }

        headers = {
            'accept': '*/*',
            'content-type': 'text/plain',
            'referer': 'https://iol.invertironline.com',
            'user-agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
        }

        symbol = ticker.replace('.BA', '')

        params = {
            'symbolName': symbol,
            'exchange': 'BCBA',
            'from': str(from_timestamp),
            'to': str(to_timestamp),
            'resolution': 'D',
        }

        response = requests.get(
            'https://iol.invertironline.com/api/cotizaciones/history',
            params=params,
            cookies=cookies,
            headers=headers,
        )

        if response.status_code == 200:
            data = response.json()
            if data.get('status') != 'ok' or 'bars' not in data:
                logger.error(f"Error in API response for {ticker}")
                return pd.DataFrame()

            df = pd.DataFrame(data['bars'])
            df['Date'] = pd.to_datetime(df['time'], unit='s')
            df['Close'] = df['close']
            df = df[['Date', 'Close']]
            df.set_index('Date', inplace=True)
            df = df.sort_index().drop_duplicates()
            return df
        else:
            logger.error(f"Error fetching data for {ticker}: Status code {response.status_code}")
            return pd.DataFrame()

    except Exception as e:
        logger.error(f"Error downloading data from IOL for {ticker}: {e}")
        return pd.DataFrame()

def descargar_datos_byma(ticker, start_date, end_date):
    try:
        from_timestamp = int(datetime.combine(start_date, datetime.min.time()).timestamp())
        to_timestamp = int(datetime.combine(end_date, datetime.max.time()).timestamp())

        cookies = {
            'JSESSIONID': '5080400C87813D22F6CAF0D3F2D70338',
            '_fbp': 'fb.2.1728347943669.954945632708052302',
        }

        headers = {
            'Accept': 'application/json, text/plain, */*',
            'Accept-Language': 'de-DE,de;q=0.9,es-AR;q=0.8,es;q=0.7,en-DE;q=0.6,en;q=0.5,en-US;q=0.4',
            'Connection': 'keep-alive',
            'DNT': '1',
            'Referer': 'https://open.bymadata.com.ar/',
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
            'sec-ch-ua': '"Google Chrome";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
            'sec-ch-ua-mobile': '?0',
            'sec-ch-ua-platform': '"Windows"',
        }

        symbol = ticker.replace('.BA', '') + ' 24HS'

        params = {
            'symbol': symbol,
            'resolution': 'D',
            'from': str(from_timestamp),
            'to': str(to_timestamp),
        }

        response = requests.get(
            'https://open.bymadata.com.ar/vanoms-be-core/rest/api/bymadata/free/chart/historical-series/history',
            params=params,
            cookies=cookies,
            headers=headers,
            verify=False
        )

        if response.status_code == 200:
            data = response.json()
            df = pd.DataFrame({
                'Date': pd.to_datetime(data['t'], unit='s'),
                'Close': data['c']
            })
            df = df.sort_values('Date').drop_duplicates(subset=['Date'])
            df.set_index('Date', inplace=True)
            return df
        else:
            logger.error(f"Error fetching data for {ticker}: Status code {response.status_code}")
            return pd.DataFrame()

    except Exception as e:
        logger.error(f"Error downloading data from ByMA Data for {ticker}: {e}")
        return pd.DataFrame()

# ─── HISTÓRICO ^MERV (Stooq ^MRV, 1988 -> 16/10/2026, escala S&P Merval) ───
# Yahoo dejó de devolver el histórico del S&P Merval (solo trae el 16/10/2026), así que este archivo
# completa todo lo anterior al primer dato disponible. Actualizar data/mrv_historico.txt cuando haga falta.
MERVAL_HISTORICO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'mrv_historico.txt')

def extender_con_historico_merval(df, start):
    """Completa hacia atrás un df de ^MERV (columna 'Close', índice de fechas o columna 'Date')
    con el histórico de Stooq, todo lo que quede antes de su primer dato y desde `start`."""
    try:
        hist = pd.read_csv(MERVAL_HISTORICO_PATH)
        hist['Date'] = pd.to_datetime(hist['<DATE>'].astype(str), format='%Y%m%d')
        hist = hist.sort_values('Date').drop_duplicates('Date').set_index('Date')[['<CLOSE>']].rename(columns={'<CLOSE>': 'Close'})
    except Exception as e:
        logger.error(f"No se pudo leer el histórico Stooq de ^MERV: {e}")
        return df
    had_date_col = df is not None and 'Date' in getattr(df, 'columns', [])
    work = df.copy() if df is not None else pd.DataFrame()
    if had_date_col:
        work = work.set_index('Date')
    if not work.empty:
        work.index = pd.to_datetime(work.index)
        if work.index.tz is not None:
            work.index = work.index.tz_localize(None)
        work.index = work.index.normalize()
        corte = work.index.min()
        work = work[['Close']] if 'Close' in work.columns else work.iloc[:, [-1]].set_axis(['Close'], axis=1)
    else:
        corte = hist.index.max() + pd.Timedelta(days=1)
    hist = hist[(hist.index < corte) & (hist.index >= pd.Timestamp(start))]
    if hist.empty:
        return df
    out = pd.concat([hist, work]).sort_index()
    out = out[~out.index.duplicated(keep='last')]
    out.index.name = 'Date'
    return out.reset_index() if had_date_col else out

@st.cache_data(ttl=86400)
def descargar_datos(ticker, start, end, source='YFinance'):
    ticker_upper = ticker.upper()
    if "uploaded_data" in st.session_state and ticker_upper in st.session_state.uploaded_data:
        df = st.session_state.uploaded_data[ticker_upper]
        start_dt = pd.to_datetime(start)
        end_dt = pd.to_datetime(end)
        df = df[(df.index >= start_dt) & (df.index <= end_dt)]
        return df
    try:
        if source == 'YFinance':
            df = descargar_datos_yfinance(ticker, start, end)
            if df.empty and ticker.endswith('.BA'):
                logger.warning(f"yfinance falló para {ticker}, intentando con analisistecnico...")
                df = descargar_datos_analisistecnico(ticker, start, end)
                if df.empty:
                    logger.warning(f"analisistecnico falló para {ticker}, intentando con iol...")
                    df = descargar_datos_iol(ticker, start, end)
                    if df.empty:
                        logger.warning(f"iol falló para {ticker}, intentando con byma...")
                        df = descargar_datos_byma(ticker, start, end)
        elif source == 'AnálisisTécnico.com.ar':
            df = descargar_datos_analisistecnico(ticker, start, end)
        elif source == 'IOL (Invertir Online)':
            df = descargar_datos_iol(ticker, start, end)
        elif source == 'ByMA Data':
            df = descargar_datos_byma(ticker, start, end)
        else:
            logger.error(f"Unknown data source: {source}")
            return pd.DataFrame()
        if ticker_upper == '^MERV':
            df = extender_con_historico_merval(df, start)  # Stooq: histórico hasta lo que traiga la fuente
            df = empalmar_merval(df, start, pd.Timestamp(end) - pd.Timedelta(days=1))  # S&P Merval -> MSCI Merval (desde 17/10/2026)
            df = a_escala_msci(df)  # todo ^MERV en escala MSCI (16/10/2026 = 100.000)
        time.sleep(5)
        return df
    except Exception as e:
        logger.error(f"Error downloading data for {ticker} from {source}: {e}")
        return pd.DataFrame()

# ------------------------------
# Helper functions
def ajustar_precios_por_splits(df, ticker):
    try:
        if df.empty:
            return df

        df = df.copy()

        all_splits = []

        if ticker in splits:
            adjustment = splits[ticker]
            if isinstance(adjustment, list):
                for paso in adjustment:
                    all_splits.append({
                        "date": paso["date"],
                        "ratio": paso["ratio"],
                        "type": paso.get("type", "divide")
                    })
            else:
                all_splits.append({
                    "date": adjustment["date"],
                    "ratio": adjustment["ratio"],
                    "type": adjustment.get("type", "divide")
                })

        if "custom_splits" in st.session_state:
            for split in st.session_state.custom_splits:
                if split["ticker"] == ticker:
                    all_splits.append({
                        "date": datetime.combine(split["date"], datetime.min.time()),
                        "ratio": split["ratio"],
                        "type": "divide"
                    })

        all_splits = sorted(all_splits, key=lambda x: x["date"])

        for split in all_splits:
            split_date = split["date"]
            ratio = split["ratio"]
            split_type = split["type"]

            if split_type == "divide":
                df.loc[df.index <= split_date, 'Close'] /= ratio
            elif split_type == "multiply":
                df.loc[df.index == split_date, 'Close'] *= ratio

        return df

    except Exception as e:
        logger.error(f"Error ajustando splits para {ticker}: {e}")
        return df


# ------------------------------------------------------------------
# Ajuste por cupones cobrados (renta + amortización) de bonos
# ------------------------------------------------------------------
CLASES_EN_USD = {"Soberanos HD", "Bopreales"}


@st.cache_data(ttl=86400)
def cargar_cashflows_bonos():
    """
    Carga el cronograma de pagos de bonos (columnas esperadas: Bono, Fecha,
    Cashflow, Clase). Cashflow es el monto pagado por cada 100 de VN, ya en
    la moneda que corresponda según la Clase (USD para 'Soberanos HD' y
    'Bopreales'; ARS para el resto).
    """
    try:
        df = pd.read_csv('cashflows_bonos.csv', parse_dates=['Fecha'])
    except Exception:
        try:
            url = "https://raw.githubusercontent.com/mau1878/Inflacion/refs/heads/main/cashflows_bonos.csv"
            df = pd.read_csv(url, parse_dates=['Fecha'])
        except Exception as e:
            logger.warning(f"No se pudo cargar cashflows_bonos.csv ({e}). Ajuste por cupones deshabilitado.")
            st.sidebar.warning("⚠️ No se pudo cargar cashflows_bonos.csv: el ajuste por cupones de bonos está deshabilitado.")
            return pd.DataFrame()
    return df


@st.cache_data(ttl=86400)
def load_mep_data():
    """
    Serie diaria del dólar MEP (Bolsa), vía ArgentinaDatos/DolarApi.
    Se usa 'venta' como proxy del tipo de cambio de conversión de un cupón
    cobrado en USD; los días sin rueda (fines de semana/feriados) se
    completan con el último valor conocido.
    """
    try:
        response = requests.get("https://api.argentinadatos.com/v1/cotizaciones/dolares/bolsa", timeout=15)
        response.raise_for_status()
        mep = pd.DataFrame(response.json())
        mep["fecha"] = pd.to_datetime(mep["fecha"])
        mep = mep.rename(columns={"venta": "MEP"})[["fecha", "MEP"]].set_index("fecha").sort_index()
        rango_completo = pd.date_range(mep.index.min(), datetime.now().date(), freq="D")
        mep = mep.reindex(rango_completo).ffill()
        return mep["MEP"]
    except Exception as e:
        logger.error(f"Error obteniendo MEP histórico: {e}")
        return pd.Series(dtype=float)


def load_ccl_data():
    """
    Serie diaria del dólar Contado con Liquidación (CCL), vía ArgentinaDatos.
    Misma fuente y misma lógica que load_mep_data (casa='contadoconliqui' en
    vez de 'bolsa'); los días sin rueda se completan con el último valor conocido.
    """
    try:
        response = requests.get("https://api.argentinadatos.com/v1/cotizaciones/dolares/contadoconliqui", timeout=15)
        response.raise_for_status()
        ccl = pd.DataFrame(response.json())
        ccl["fecha"] = pd.to_datetime(ccl["fecha"])
        ccl = ccl.rename(columns={"venta": "CCL"})[["fecha", "CCL"]].set_index("fecha").sort_index()
        rango_completo = pd.date_range(ccl.index.min(), datetime.now().date(), freq="D")
        ccl = ccl.reindex(rango_completo).ffill()
        return ccl["CCL"]
    except Exception as e:
        logger.error(f"Error obteniendo CCL histórico: {e}")
        return pd.Series(dtype=float)


def _resolver_ticker_bono(ticker, cashflows_df):
    """Normaliza el ticker ingresado (ej. 'AL30', 'AL30.BA') contra el
    ticker usado en el CSV de cashflows (ej. 'AL30D')."""
    base = ticker.upper().replace('.BA', '')
    tickers_csv = set(cashflows_df['Bono'].unique())
    if base in tickers_csv:
        return base
    if f"{base}D" in tickers_csv:
        return f"{base}D"
    if base.endswith('D') and base[:-1] in tickers_csv:
        return base[:-1]
    return None


def ajustar_precios_por_cupones(df, ticker, cashflows_df, mep_series, metodo='limpio'):
    """
    Ajusta la serie por los cupones (renta + amortización) cobrados, en una
    de dos metodologías:

    - metodo='limpio' (default): "precio limpio" ex-cupón. Escala el PASADO
      hacia abajo para que empalme con el precio real de hoy (que queda sin
      tocar). Muestra la evolución del precio de capital, no incluye la
      plata efectivamente cobrada por cupones.

    - metodo='retorno_total': simula que cada cupón cobrado se reinvirtió en
      el mismo bono al precio vigente ese día, escalando el FUTURO hacia
      arriba desde cada pago (como un índice de retorno total con
      reinversión). Muestra capital + income; termina por encima del precio
      limpio.

    Si la clase del bono cobra en USD (Soberanos HD / Bopreales), el cupón
    se convierte a ARS con el MEP de la fecha de pago.
    Si el ticker no matchea ningún bono del CSV, devuelve `df` sin cambios.
    """
    try:
        if df.empty or cashflows_df is None or cashflows_df.empty:
            return df

        ticker_csv = _resolver_ticker_bono(ticker, cashflows_df)
        if ticker_csv is None:
            return df

        pagos = cashflows_df[cashflows_df['Bono'] == ticker_csv].sort_values('Fecha')
        if pagos.empty:
            return df

        cobra_en_usd = pagos['Clase'].iloc[0] in CLASES_EN_USD

        df = df.copy()
        precio_inicial_antes = df['Close'].iloc[0]
        factor = pd.Series(1.0, index=df.index)
        aplicados = 0
        sin_mep = 0

        for _, pago in pagos.iterrows():
            fecha_pago = pd.Timestamp(pago['Fecha'])
            if fecha_pago > df.index.max():
                continue  # el pago todavía no ocurrió dentro del rango mostrado

            # Por liquidación en 24hs, el bono cotiza ex-cupón desde la rueda
            # ANTERIOR a la fecha de pago del cronograma (no desde la fecha de
            # pago en sí). Esa rueda es donde realmente cae el precio.
            dias_previos = df.index[df.index < fecha_pago]
            if dias_previos.empty:
                continue  # no hay rueda anterior dentro del rango mostrado
            fecha_ex = dias_previos.max()

            monto = pago['Cashflow']
            if cobra_en_usd:
                if mep_series is None or mep_series.empty or fecha_pago not in mep_series.index:
                    sin_mep += 1
                    logger.warning(f"Sin MEP para {fecha_pago.date()}, se omite cupón de {ticker_csv} en esa fecha.")
                    continue
                monto = monto * mep_series.loc[fecha_pago]

            precio_ref = df.loc[fecha_ex, 'Close']
            if precio_ref <= 0:
                continue

            if metodo == 'retorno_total':
                factor.loc[df.index >= fecha_ex] *= (precio_ref + monto) / precio_ref
            else:
                factor.loc[df.index < fecha_ex] *= precio_ref / (precio_ref + monto)
            aplicados += 1

        df['Close'] = df['Close'] * factor

        # Feedback visible para poder diagnosticar si el ajuste se está aplicando
        etiqueta_metodo = 'retorno total, cupones reinvertidos' if metodo == 'retorno_total' else 'precio limpio'
        mensaje = (
            f"💰 {ticker} → cupones de **{ticker_csv}** ({etiqueta_metodo}) "
            f"({'USD vía MEP' if cobra_en_usd else 'ARS'}): {aplicados} aplicado(s) en el rango mostrado"
        )
        if sin_mep:
            mensaje += f", {sin_mep} sin convertir por falta de MEP en esa fecha"
        mensaje += (
            f" | factor acumulado máx: {factor.max():.4f} | "
            f"precio en {df.index.min().date()}: {precio_inicial_antes:,.2f} → {df['Close'].iloc[0]:,.2f}"
        )
        st.caption(mensaje)

        return df

    except Exception as e:
        logger.error(f"Error ajustando cupones para {ticker}: {e}")
        st.warning(f"No se pudo ajustar por cupones para {ticker}: {e}")
        return df


def format_arg_amount(amount, decimals=2):
    if abs(amount) < 1e-6 and amount != 0:
        formatted_normal = f"{amount:,.12f}".replace(",", "X").replace(".", ",").replace("X", ".")
        formatted_scientific = f"{amount:.8e}".replace("e", "×10^")
        return formatted_normal, formatted_scientific
    formatted_normal = f"{amount:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return formatted_normal, None


def amount_to_words(amount, currency, decimals=2):
    if abs(amount) < 1e-6 and amount != 0:
        formatted_normal, _ = format_arg_amount(amount, 12)
        return f"Valor muy pequeño: {formatted_normal} {currency}"

    entero = int(round(amount))
    decimales = int(round((amount - entero) * (10 ** decimals)))

    try:
        word_part = num2words(entero, lang='es').capitalize()
    except OverflowError:
        try:
            word_part = num2words(entero, lang='en').capitalize() + " (en inglés)"
        except OverflowError:
            formatted_normal, _ = format_arg_amount(amount, decimals)
            return f"Valor demasiado grande para expresar en palabras: {formatted_normal} {currency}"

    if decimales > 0:
        try:
            decimal_words = num2words(decimales, lang='es').capitalize()
            return f"{word_part} {currency} con {decimal_words} centavos"
        except OverflowError:
            decimal_words = num2words(decimales, lang='en').capitalize() + " (en inglés)"
            return f"{word_part} {currency} con {decimal_words} centavos"

    return f"{word_part} {currency}"
def _extrapolar_hasta_hoy(cpi_mensual: pd.DataFrame, meses_promedio: int = 3) -> tuple[pd.DataFrame, pd.Timestamp]:
    """
    Recibe un DataFrame mensual con columna 'CPI_MoM' (tasa mensual, ej. 0.04 = 4%)
    indexado por fecha. Devuelve:
      - el mismo DataFrame con filas mensuales sintéticas agregadas hasta el mes actual,
        usando el promedio de la tasa de los últimos `meses_promedio` meses reales.
      - la fecha del último dato REAL (para mostrar el aviso).
    """
    cpi_mensual = cpi_mensual.sort_index()
    ultima_fecha_real = cpi_mensual.index.max()
    tasa_promedio = cpi_mensual['CPI_MoM'].tail(meses_promedio).mean()

    hoy = pd.Timestamp(datetime.now().date())
    if ultima_fecha_real >= hoy.to_period('M').to_timestamp():
        # Ya hay dato del mes actual, no hace falta extrapolar
        return cpi_mensual, ultima_fecha_real

    # Generar fechas mensuales sintéticas desde el mes siguiente al último real, hasta el mes actual
    fechas_sinteticas = pd.date_range(
        start=ultima_fecha_real + pd.offsets.MonthBegin(1),
        end=hoy,
        freq='MS'
    )
    if len(fechas_sinteticas) == 0:
        return cpi_mensual, ultima_fecha_real

    filas_sinteticas = pd.DataFrame(
        {'CPI_MoM': [tasa_promedio] * len(fechas_sinteticas)},
        index=fechas_sinteticas
    )
    cpi_extendido = pd.concat([cpi_mensual[['CPI_MoM']], filas_sinteticas])
    cpi_extendido = cpi_extendido[~cpi_extendido.index.duplicated(keep='first')]
    return cpi_extendido, ultima_fecha_real


def _construir_serie_diaria(cpi_mensual_extendido: pd.DataFrame) -> pd.Series:
    cpi = cpi_mensual_extendido.sort_index().copy()
    cpi['Cumulative_Inflation'] = (1 + cpi['CPI_MoM']).cumprod()
    hoy = pd.Timestamp(datetime.now().date())
    # Aseguramos que la interpolación diaria llegue hasta hoy
    if cpi.index.max() < hoy:
        cpi.loc[hoy] = np.nan
        cpi = cpi.sort_index()
    daily = cpi['Cumulative_Inflation'].resample('D').interpolate(method='linear')
    daily = daily.ffill()  # por si el último tramo quedó NaN
    daily.index = pd.to_datetime(daily.index)
    if daily.index.tz is not None:
        daily.index = daily.index.tz_localize(None)
    return daily
# ------------------------------------------------------------------
# ARGENTINA - API Argentina Datos (INDEC)
# ------------------------------------------------------------------
@st.cache_data(ttl=86400)
def load_cpi_data():
    try:
        url = "https://api.argentinadatos.com/v1/finanzas/indices/inflacion"
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        data = response.json()
        cpi_api = pd.DataFrame(data)
        cpi_api = cpi_api.rename(columns={"fecha": "Date", "valor": "CPI_MoM_pct"})
        cpi_api["Date"] = pd.to_datetime(cpi_api["Date"])
        cpi_api["CPI_MoM"] = cpi_api["CPI_MoM_pct"] / 100.0
        cpi_api.set_index("Date", inplace=True)
        cpi_api = cpi_api[["CPI_MoM"]]

        # 2007-2016: se prefiere el CSV curado por la manipulación histórica del INDEC.
        try:
            cpi_csv = pd.read_csv('inflaciónargentina2.csv')
            cpi_csv['Date'] = pd.to_datetime(cpi_csv['Date'], format='%d/%m/%Y')
            cpi_csv.set_index('Date', inplace=True)
            cpi_csv = cpi_csv[['CPI_MoM']]

            mask_indec = (cpi_api.index >= '2007-01-01') & (cpi_api.index <= '2016-12-31')
            cpi_api = cpi_api[~mask_indec]

            mask_csv = (cpi_csv.index >= '2007-01-01') & (cpi_csv.index <= '2016-12-31')
            cpi_curado = cpi_csv[mask_csv]

            cpi = pd.concat([cpi_api, cpi_curado]).sort_index()
            cpi = cpi[~cpi.index.duplicated(keep='last')]
        except Exception as e:
            logger.warning(f"No se pudo aplicar el CSV curado 2007-2016 ({e}). Usando solo API.")
            cpi = cpi_api

        cpi_extendido, ultima_fecha_real = _extrapolar_hasta_hoy(cpi)
        daily = _construir_serie_diaria(cpi_extendido)
        st.session_state['ipc_arg_ultima_fecha_real'] = ultima_fecha_real
        return daily
    except Exception as e:
        st.warning(f"No se pudo obtener el IPC de la API ({e}). Usando CSV local como respaldo.")
        return _load_cpi_data_csv_fallback()


def _load_cpi_data_csv_fallback():
    try:
        cpi = pd.read_csv('inflaciónargentina2.csv')
        cpi['Date'] = pd.to_datetime(cpi['Date'], format='%d/%m/%Y')
        cpi.set_index('Date', inplace=True)
        cpi_extendido, ultima_fecha_real = _extrapolar_hasta_hoy(cpi)
        daily = _construir_serie_diaria(cpi_extendido)
        st.session_state['ipc_arg_ultima_fecha_real'] = ultima_fecha_real
        return daily
    except Exception as e:
        st.error(f"Error loading CPI fallback CSV: {e}")
        st.stop()


# ------------------------------------------------------------------
# ESTADOS UNIDOS - FRED API (CPIAUCSL)
# ------------------------------------------------------------------
@st.cache_data(ttl=86400)
def load_us_cpi_data():
    try:
        api_key = os.environ.get("FRED_API_KEY") or st.secrets.get("FRED_API_KEY", None)
        if not api_key:
            raise ValueError("Falta FRED_API_KEY (variable de entorno o st.secrets).")
        url = "https://api.stlouisfed.org/fred/series/observations"
        params = {"series_id": "CPIAUCSL", "api_key": api_key, "file_type": "json"}
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()["observations"]
        cpi = pd.DataFrame(data)[["date", "value"]]
        cpi = cpi.rename(columns={"date": "Date", "value": "CPI_Level"})
        cpi["Date"] = pd.to_datetime(cpi["Date"])
        cpi["CPI_Level"] = pd.to_numeric(cpi["CPI_Level"], errors="coerce")
        cpi.dropna(subset=["CPI_Level"], inplace=True)
        cpi.set_index("Date", inplace=True)
        cpi.sort_index(inplace=True)
        cpi["CPI_MoM"] = cpi["CPI_Level"].pct_change()
        cpi.dropna(subset=["CPI_MoM"], inplace=True)
        cpi_api = cpi[["CPI_MoM"]]

        # La API (CPIAUCSL, desestacionalizada) arranca en 1947. Se completa con el
        # CSV para 1913-1946 (única serie oficial disponible para ese tramo; no está
        # desestacionalizada, pero no hay superposición de fechas con la API).
        try:
            url_csv = "https://raw.githubusercontent.com/mau1878/Inflacion/refs/heads/main/inflaci%C3%B3nUSA.csv"
            cpi_csv = pd.read_csv(url_csv)
            cpi_csv['Date'] = pd.to_datetime(cpi_csv['Date'], format='%d/%m/%Y')
            cpi_csv.set_index('Date', inplace=True)
            cpi_csv = cpi_csv[['CPI_MoM']]

            primera_fecha_api = cpi_api.index.min()
            cpi_pre_api = cpi_csv[cpi_csv.index < primera_fecha_api]

            cpi = pd.concat([cpi_pre_api, cpi_api]).sort_index()
            cpi = cpi[~cpi.index.duplicated(keep='last')]
        except Exception as e:
            logger.warning(f"No se pudo completar el CPI de EE.UU. con el CSV pre-1947 ({e}). Usando solo API.")
            cpi = cpi_api

        cpi_extendido, ultima_fecha_real = _extrapolar_hasta_hoy(cpi)
        daily = _construir_serie_diaria(cpi_extendido)
        st.session_state['ipc_usa_ultima_fecha_real'] = ultima_fecha_real
        return daily
    except Exception as e:
        st.warning(f"No se pudo obtener el CPI de EE.UU. desde FRED ({e}). Usando CSV de respaldo.")
        return _load_us_cpi_data_csv_fallback()


def _load_us_cpi_data_csv_fallback():
    try:
        url = "https://raw.githubusercontent.com/mau1878/Inflacion/refs/heads/main/inflaci%C3%B3nUSA.csv"
        cpi = pd.read_csv(url)
        cpi['Date'] = pd.to_datetime(cpi['Date'], format='%d/%m/%Y')
        cpi.set_index('Date', inplace=True)
        cpi_extendido, ultima_fecha_real = _extrapolar_hasta_hoy(cpi)
        daily = _construir_serie_diaria(cpi_extendido)
        st.session_state['ipc_usa_ultima_fecha_real'] = ultima_fecha_real
        return daily
    except Exception as e:
        st.error(f"Error loading US CPI fallback CSV: {e}")
        st.stop()
def mostrar_avisos_extrapolacion():
    """
    Llamar esto en el cuerpo principal del script, justo después de:
        daily_cpi = load_cpi_data()
        daily_us_cpi = load_us_cpi_data()
    """
    hoy = pd.Timestamp(datetime.now().date())
    fecha_arg = st.session_state.get('ipc_arg_ultima_fecha_real')
    fecha_usa = st.session_state.get('ipc_usa_ultima_fecha_real')

    if fecha_arg is not None and fecha_arg < hoy.to_period('M').to_timestamp():
        st.caption(
            f"⚠️ IPC Argentina: último dato oficial publicado es de "
            f"{fecha_arg.strftime('%B %Y')}. Los días posteriores usan una "
            f"estimación basada en el promedio de los últimos 3 meses."
        )
    if fecha_usa is not None and fecha_usa < hoy.to_period('M').to_timestamp():
        st.caption(
            f"⚠️ CPI EE.UU.: último dato oficial publicado es de "
            f"{fecha_usa.strftime('%B %Y')}. Los días posteriores usan una "
            f"estimación basada en el promedio de los últimos 3 meses."
        )

# Load CPI data
daily_cpi = load_cpi_data()
daily_us_cpi = load_us_cpi_data()
mostrar_avisos_extrapolacion()

# Load bond cashflows + MEP (para ajuste por cupones cobrados)
cashflows_bonos = cargar_cashflows_bonos()
daily_mep = load_mep_data()
daily_ccl = load_ccl_data()

# ------------------------------
# Streamlit UI
st.title('Ajustadora de acciones del Merval por inflación - MTaurus - [X: MTaurus_ok](https://x.com/MTaurus_ok)')

# Sidebar configuration (global)
st.sidebar.title("Configuración")
data_source = st.sidebar.radio(
    "Fuente de datos:",
    ('YFinance', 'AnálisisTécnico.com.ar', 'IOL (Invertir Online)', 'ByMA Data')
)

st.sidebar.markdown("""
### Información sobre fuentes de datos:
- **YFinance**: Datos internacionales, mejor para tickers extranjeros
- **AnálisisTécnico.com.ar**: Datos locales, mejor para tickers argentinos
- **IOL**: Datos locales con acceso a bonos y otros instrumentos
- **ByMA Data**: Datos oficiales del mercado argentino

*Nota: Algunos tickers pueden no estar disponibles en todas las fuentes.*
""")

st.sidebar.subheader("Paleta de colores de los gráficos")
paletas_disponibles = {
    'Clásico': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b'],
    'Deep (Seaborn)': sns.color_palette('deep', 10).as_hex(),
    'Muted (Seaborn)': sns.color_palette('muted', 10).as_hex(),
    'Bright (Seaborn)': sns.color_palette('bright', 10).as_hex(),
    'Pastel (Seaborn)': sns.color_palette('pastel', 10).as_hex(),
    'Colorblind (Seaborn)': sns.color_palette('colorblind', 10).as_hex(),
    'Dark (Seaborn)': sns.color_palette('dark', 10).as_hex(),
}
paleta_seleccionada = st.sidebar.selectbox(
    "Elegí la paleta de colores para las líneas de los gráficos:",
    list(paletas_disponibles.keys()),
    key='paleta_colores_select'
)
colors = paletas_disponibles[paleta_seleccionada]

data_line_width = st.sidebar.slider(
    "Grosor de la línea de datos (precio/variación)",
    min_value=0.5, max_value=5.0, value=1.5, step=0.5,
    key="data_line_width",
)

sma_line_width = st.sidebar.slider(
    "Grosor de la línea SMA (solo Plotly)",
    min_value=0.5, max_value=5.0, value=1.5, step=0.5,
    key="sma_line_width",
)

st.sidebar.subheader("Cargar datos personalizados desde CSV")
if "uploaded_data" not in st.session_state:
    st.session_state.uploaded_data = {}
uploaded_files = st.sidebar.file_uploader("Subir archivos CSV", type=['csv'], accept_multiple_files=True)
for uploaded_file in uploaded_files:
    filename = uploaded_file.name.lower()
    ticker = filename.replace('_d.csv', '').replace('.csv', '').upper()
    try:
        df = pd.read_csv(uploaded_file, parse_dates=['Date'], index_col='Date')
        if 'Close' not in df.columns:
            st.sidebar.error(f"El CSV {uploaded_file.name} debe tener columna 'Close'.")
            continue
        st.session_state.uploaded_data[ticker] = df[['Close']]
        st.sidebar.success(f"Datos cargados para {ticker} desde {uploaded_file.name}")
    except Exception as e:
        st.sidebar.error(f"Error al cargar {uploaded_file.name}: {e}")

st.sidebar.subheader("Ajustes Manuales de Splits")

custom_split_ticker = st.sidebar.text_input(
    "Ingresa el ticker para ajustes de splits (por ejemplo, GLOB.BA):",
    key="custom_split_ticker_input"
)

if "custom_splits" not in st.session_state:
    st.session_state.custom_splits = []

with st.sidebar.form(key="split_form"):
    split_ratio = st.number_input(
        "Ingresa el ratio de split (por ejemplo, 3 para un split 3:1):",
        min_value=1.0,
        step=0.1,
        key="split_ratio_input"
    )
    split_date = st.date_input(
        "Selecciona la fecha del split:",
        min_value=datetime(2000, 1, 1).date(),
        max_value=datetime.now().date(),
        key="split_date_input"
    )
    submit_split = st.form_submit_button("Agregar Split")

    if submit_split and custom_split_ticker:
        st.session_state.custom_splits.append({
            "ticker": custom_split_ticker.strip().upper(),
            "ratio": split_ratio,
            "date": split_date
        })
        st.sidebar.success(f"Split agregado: {split_ratio} en {split_date} para {custom_split_ticker}")

if st.session_state.custom_splits:
    st.sidebar.write("Splits Personalizados Agregados:")
    for i, split in enumerate(st.session_state.custom_splits):
        st.sidebar.write(
            f"Ticker: {split['ticker']}, Ratio: {split['ratio']}, Fecha: {split['date']}"
        )
        if st.sidebar.button(f"Eliminar Split {i+1}", key=f"remove_split_{i}"):
            st.session_state.custom_splits.pop(i)
            st.sidebar.success("Split eliminado.")

st.sidebar.subheader("Eventos Personalizados")

if "custom_events" not in st.session_state:
    st.session_state.custom_events = []

def _eventos_a_texto(eventos):
    return "\n".join(
        f"{e['ticker']},{e['date'].strftime('%Y-%m-%d')},{e['description']}"
        for e in eventos
    )

eventos_texto = st.sidebar.text_area(
    "Un evento por línea — formato: TICKER,AAAA-MM-DD,Descripción",
    value=_eventos_a_texto(st.session_state.custom_events),
    height=150,
    key="eventos_texto_input",
    help="Ejemplo:\nGGAL.BA,2024-03-15,Ganancias Q1\nYPFD.BA,2024-06-01,Anuncio dividendo",
)

if st.sidebar.button("Guardar eventos"):
    nuevos_eventos, errores = [], []
    for i, linea in enumerate(eventos_texto.splitlines(), start=1):
        linea = linea.strip()
        if not linea:
            continue
        partes = linea.split(",", 2)
        if len(partes) != 3:
            errores.append(f"Línea {i}: faltan comas (se esperan 3 campos)")
            continue
        ticker, fecha_str, descripcion = (p.strip() for p in partes)
        try:
            fecha = datetime.strptime(fecha_str, "%Y-%m-%d").date()
        except ValueError:
            errores.append(f"Línea {i}: fecha inválida '{fecha_str}' (usar AAAA-MM-DD)")
            continue
        if not ticker or not descripcion:
            errores.append(f"Línea {i}: ticker o descripción vacíos")
            continue
        nuevos_eventos.append({"ticker": ticker.upper(), "date": fecha, "description": descripcion})

    st.session_state.custom_events = nuevos_eventos
    if errores:
        st.sidebar.error("Algunas líneas no se cargaron:\n" + "\n".join(errores))
    else:
        st.sidebar.success(f"{len(nuevos_eventos)} eventos guardados.")

if st.session_state.custom_events:
    st.sidebar.caption(f"{len(st.session_state.custom_events)} eventos cargados.")

# ------------------------------------------------------------------
# Helpers para la pestaña Custom Calculations (independiente de la pestaña Argentina)
# ------------------------------------------------------------------
_TICKER_REGEX = re.compile(r'(?<![A-Za-z0-9_.])\^?[A-Za-z][A-Za-z0-9]*(?:\.[A-Za-z]{1,3})?(?![A-Za-z0-9_])')


def detectar_tickers_expresion(expr):
    """Devuelve [(inicio, fin, TICKER)] con los tickers hallados en la expresión.
    Ignora funciones (nombre seguido de '('), métodos (.mean) y números (1e3)."""
    hallados = []
    for m in _TICKER_REGEX.finditer(expr):
        if expr[m.end():].lstrip().startswith('('):
            continue
        hallados.append((m.start(), m.end(), m.group(0).upper()))
    return hallados


def nombre_variable_ticker(ticker):
    return ticker.replace('^', 'IDX_').replace('.', '_')


def split_expresiones(expr):
    """Divide una entrada por comas de primer nivel (fuera de paréntesis/corchetes),
    para poder graficar varias expresiones a la vez: 'A/B, A/C'."""
    partes, nivel, actual = [], 0, []
    for ch in expr:
        if ch in '([{':
            nivel += 1
        elif ch in ')]}':
            nivel -= 1
        if ch == ',' and nivel == 0:
            partes.append(''.join(actual))
            actual = []
        else:
            actual.append(ch)
    partes.append(''.join(actual))
    return [x.strip() for x in partes if x.strip()]


def obtener_serie_nominal(ticker, start, end, source, metodo_cupones='limpio'):
    """Descarga un ticker y aplica el mismo pipeline que la pestaña Argentina
    (splits + cupones), devolviendo la serie 'Close' nominal, o None si no hay datos."""
    df = descargar_datos(ticker, start, end, source)
    if df is None or df.empty:
        return None
    df = df.copy()
    if 'Date' in df.columns:
        df.set_index('Date', inplace=True)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    if source in ['IOL (Invertir Online)', 'ByMA Data'] and len(df.columns) == 1:
        df = df.rename(columns={df.columns[0]: 'Close'})
    df = df[~df.index.duplicated(keep='last')]
    df = ajustar_precios_por_splits(df, ticker)
    df = ajustar_precios_por_cupones(df, ticker, cashflows_bonos, daily_mep, metodo=metodo_cupones)
    return df['Close'] if 'Close' in df.columns else None

# Main content in tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Inflation Calculator", "Argentine Stock Adjuster", "Custom Calculations", "Volatility Analysis", "US Stock Adjuster"])

with tab1:
    st.subheader('Calculador de precios por inflación (Argentina)')

    st.markdown("""
    Esta calculadora te dice cuánto valdría **hoy** una plata que tenías en el pasado
    (o cuánto necesitabas en el pasado para comprar lo mismo que hoy).

    **Dos efectos separados que hay que tener en cuenta:**
    1. **Inflación**: con el tiempo, los precios suben y el dinero pierde poder de compra.
    2. **Cambios de moneda**: además de la inflación, Argentina cambió de moneda varias
       veces y le "sacó ceros" a los billetes para simplificarlos:
       - Peso Moneda Nacional (hasta 1970)
       - Peso Ley 18.188 (1970 en adelante, se sacaron 2 ceros)
       - Peso Argentino (1983 en adelante, se sacaron 4 ceros)
       - Austral (1985 en adelante, se sacaron 3 ceros)
       - Peso (1992 en adelante, se sacaron 4 ceros — es la moneda actual)

       Por ejemplo: $10.000.000 de Pesos Moneda Nacional (antes de 1970) equivalen,
       **solo por los cambios de moneda** (sin contar la inflación), a $1 Peso actual.
    """)

    value_choice = st.radio(
        "¿Qué querés calcular?",
        ('Fecha de Inicio', 'Fecha de Fin'),
        captions=[
            "Tengo un monto en el pasado y quiero saber cuánto vale hoy",
            "Tengo un monto de hoy y quiero saber cuánto necesitaba en el pasado"
        ],
        key='value_choice_radio'
    )

    incluir_cambios_moneda = st.checkbox(
        'Tener en cuenta los cambios de moneda (además de la inflación)',
        value=True,
        help=(
            "Si lo dejás tildado, además del ajuste por inflación te muestro el "
            "equivalente en Pesos de hoy, aplicando también la quita de ceros de "
            "cada cambio de moneda. Si lo destildás, solo ves el ajuste por "
            "inflación, en la moneda de esa época."
        ),
        key='incluir_cambios_moneda'
    )

    st.caption(
        "⚠️ Estos cálculos son aproximados: usan el IPC mensual interpolado día a día. "
        "Cuanto más largo el período o más alta la inflación acumulada, menos exacto "
        "es el resultado en el día a día (aunque el número final es confiable)."
    )

    if value_choice == 'Fecha de Inicio':
        start_date = st.date_input(
            'Selecciona la fecha de inicio:',
            min_value=daily_cpi.index.min().date(),
            max_value=daily_cpi.index.max().date(),
            value=daily_cpi.index.min().date(),
            key='start_date_input'
        )
        end_date = st.date_input(
            'Selecciona la fecha de fin:',
            min_value=daily_cpi.index.min().date(),
            max_value=daily_cpi.index.max().date(),
            value=daily_cpi.index.max().date(),
            key='end_date_input'
        )
        start_value = st.number_input(
            'Ingresa el monto que tenías en la fecha de inicio:',
            min_value=0.0,
            value=100.0,
            key='start_value_input'
        )

        start_dt = datetime.combine(start_date, datetime.min.time())
        moneda_inicio = get_currency(start_dt)

        try:
            start_inflation = daily_cpi.loc[pd.to_datetime(start_date)]
            end_inflation = daily_cpi.loc[pd.to_datetime(end_date)]
            factor = end_inflation / start_inflation
            end_value_misma_moneda = start_value * factor

            start_fmt, _ = format_arg_amount(start_value)
            end_fmt, end_fmt_sci = format_arg_amount(end_value_misma_moneda)

            st.markdown("#### Resultado")
            st.write(f"**Monto original:** {moneda_inicio} {start_fmt} (al {start_date.strftime('%d/%m/%Y')})")
            st.caption(amount_to_words(start_value, moneda_inicio))

            st.write(
                f"**Ajustado solo por inflación**, en la misma moneda de esa época "
                f"({moneda_inicio}): {moneda_inicio} {end_fmt}"
                + (f" ({end_fmt_sci})" if end_fmt_sci else "")
            )
            st.caption(
                f"Esto responde: ¿cuántos {moneda_inicio} necesitarías hoy, "
                f"**en esa misma moneda vieja**, para tener el mismo poder de compra? "
                "No tiene en cuenta que esa moneda ya no existe."
            )
            st.caption(amount_to_words(end_value_misma_moneda, moneda_inicio))

            if incluir_cambios_moneda:
                start_en_pesos_actuales = to_current_peso(start_value, start_dt)
                end_en_pesos_actuales = start_en_pesos_actuales * factor

                pesos_ini_fmt, pesos_ini_sci = format_arg_amount(start_en_pesos_actuales, 8)
                pesos_fin_fmt, pesos_fin_sci = format_arg_amount(end_en_pesos_actuales)

                st.write("---")
                st.write(
                    f"**Solo por el cambio de moneda** (sin inflación), esos "
                    f"{moneda_inicio} {start_fmt} equivalen hoy a: ARS {pesos_ini_fmt}"
                    + (f" ({pesos_ini_sci})" if pesos_ini_sci else "")
                )

                st.write(
                    f"**Resultado final (inflación + cambio de moneda), en Pesos actuales:** "
                    f"ARS {pesos_fin_fmt}" + (f" ({pesos_fin_sci})" if pesos_fin_sci else "")
                )
                st.caption(
                    "Este es el número más útil en la práctica: cuántos Pesos de hoy "
                    "necesitarías para tener el mismo poder de compra que tenías en la "
                    "fecha de inicio, contando todo (inflación y cambios de moneda)."
                )
                st.caption(amount_to_words(end_en_pesos_actuales, 'pesos'))
        except KeyError as e:
            st.error(f"Error al obtener la inflación para las fechas seleccionadas: {e}")

    else:
        start_date = st.date_input(
            'Selecciona la fecha de inicio:',
            min_value=daily_cpi.index.min().date(),
            max_value=daily_cpi.index.max().date(),
            value=daily_cpi.index.min().date(),
            key='start_date_end_date_input'
        )
        end_date = st.date_input(
            'Selecciona la fecha de fin:',
            min_value=start_date,
            max_value=daily_cpi.index.max().date(),
            value=daily_cpi.index.max().date(),
            key='end_date_end_date_input'
        )
        end_value = st.number_input(
            'Ingresa el monto que tenés en la fecha de fin:',
            min_value=0.0,
            value=100.0,
            key='end_value_input'
        )

        start_dt = datetime.combine(start_date, datetime.min.time())
        end_dt = datetime.combine(end_date, datetime.min.time())
        moneda_inicio = get_currency(start_dt)
        moneda_fin = get_currency(end_dt)

        try:
            start_inflation = daily_cpi.loc[pd.to_datetime(start_date)]
            end_inflation = daily_cpi.loc[pd.to_datetime(end_date)]
            factor = end_inflation / start_inflation
            start_value_misma_moneda = end_value / factor

            end_fmt, _ = format_arg_amount(end_value)
            start_fmt, start_fmt_sci = format_arg_amount(start_value_misma_moneda)

            st.markdown("#### Resultado")
            st.write(f"**Monto de referencia:** {moneda_fin} {end_fmt} (al {end_date.strftime('%d/%m/%Y')})")
            st.caption(amount_to_words(end_value, moneda_fin))

            st.write(
                f"**Deflactado solo por inflación**, en la misma moneda ({moneda_fin}): "
                f"{moneda_fin} {start_fmt}" + (f" ({start_fmt_sci})" if start_fmt_sci else "")
            )
            st.caption(
                f"Esto responde: ¿cuántos {moneda_fin} necesitabas en la fecha de "
                "inicio para tener el mismo poder de compra? Sin tener en cuenta "
                "que en esa época podía existir otra moneda."
            )
            st.caption(amount_to_words(start_value_misma_moneda, moneda_fin))

            if incluir_cambios_moneda:
                end_en_pesos_actuales = to_current_peso(end_value, end_dt)
                start_en_pesos_actuales = end_en_pesos_actuales / factor
                start_moneda_historica = from_current_peso(start_en_pesos_actuales, start_dt)

                pesos_fin_fmt, pesos_fin_sci = format_arg_amount(end_en_pesos_actuales)
                hist_fmt, hist_sci = format_arg_amount(start_moneda_historica, 8)

                st.write("---")
                st.write(
                    f"**Solo por el cambio de moneda**, ese monto equivale hoy a: "
                    f"ARS {pesos_fin_fmt}" + (f" ({pesos_fin_sci})" if pesos_fin_sci else "")
                )
                st.caption(amount_to_words(end_en_pesos_actuales, 'pesos'))

                st.write(
                    f"**Resultado final, en la moneda que circulaba el "
                    f"{start_date.strftime('%d/%m/%Y')} ({moneda_inicio}):** "
                    f"{moneda_inicio} {hist_fmt}" + (f" ({hist_sci})" if hist_sci else "")
                )
                st.caption(
                    f"Esto te dice cuántos billetes de {moneda_inicio} necesitabas en "
                    "esa fecha para comprar lo mismo que hoy — contando inflación y "
                    "cambios de moneda."
                )
                st.caption(amount_to_words(start_moneda_historica, moneda_inicio))
        except KeyError as e:
            st.error(f"Error al obtener la inflación para las fechas seleccionadas: {e}")

with tab2:
    st.subheader('Ajustadora de acciones por inflación (Argentina)')

    tickers_input = st.text_input(
        'Ingresa los tickers de acciones separados por comas (por ejemplo, AAPL.BA, MSFT.BA, META):',
        key='tickers_input_arg'
    )

    sma_period = st.number_input(
        'Ingresa el número de periodos para el SMA del primer ticker:',
        min_value=1,
        value=10,
        key='sma_period_input_arg'
    )

    plot_start_date = st.date_input(
        'Selecciona la fecha de inicio para los datos mostrados en el gráfico:',
        min_value=daily_cpi.index.min().date(),
        max_value=daily_cpi.index.max().date(),
        value=(daily_cpi.index.max() - timedelta(days=365)).date(),
        key='plot_start_date_input_arg'
    )

    plot_end_date = st.date_input(
        'Selecciona la fecha de fin para los datos mostrados en el gráfico:',
        min_value=plot_start_date,
        max_value=daily_cpi.index.max().date(),
        value=daily_cpi.index.max().date(),
        key='plot_end_date_input_arg'
    )

    force_inflation_arg = st.checkbox('Aplicar ajuste por inflación a todos los tickers (incluyendo no-.BA)', value=False, key='force_inflation_arg')

    show_percentage = st.checkbox('Mostrar valores ajustados por inflación como porcentajes', value=False, key='show_percentage_arg')
    show_percentage_from_recent = st.checkbox(
        'Mostrar valores ajustados por inflación como porcentajes desde el valor más reciente',
        value=False,
        key='show_percentage_from_recent_arg'
    )

    is_percentage_mode = show_percentage or show_percentage_from_recent
    if not is_percentage_mode:
        use_log_scale_arg = st.checkbox('Usar escala logarítmica en el eje Y', value=False, key='use_log_scale_arg')
    else:
        use_log_scale_arg = False

    show_nominal_ghost_arg = st.checkbox(
        'Incluir línea fantasma con el valor nominal (sin ajustar por inflación)',
        value=False,
        key='show_nominal_ghost_arg'
    )
    show_usd_ghost_arg = st.checkbox(
        'Incluir línea fantasma con el precio en USD (MEP o CCL)',
        value=False,
        key='show_usd_ghost_arg'
    )
    if show_usd_ghost_arg:
        usd_ghost_referencia_arg = st.radio(
            'Referencia de dólar a usar:',
            ('MEP', 'CCL'),
            index=0,
            key='usd_ghost_referencia_arg',
            help=(
                'MEP: dólar bolsa, liquidado íntegramente dentro del sistema financiero '
                'argentino; más líquido y el benchmark estándar para "¿le gané al dólar?". '
                'CCL: contado con liqui, la pata en dólares se liquida en el exterior; suele '
                'cotizar con una prima sobre el MEP (la "brecha").'
            )
        )
    else:
        usd_ghost_referencia_arg = 'MEP'
    if show_usd_ghost_arg and not is_percentage_mode:
        usd_ghost_modo_label = st.radio(
            f'Cómo mostrar la línea de USD {usd_ghost_referencia_arg}:',
            (
                'Rebasado al precio inicial del ticker (mismo eje, recomendado)',
                'Precio absoluto en USD (eje secundario)',
            ),
            index=0,
            key='usd_ghost_modo_arg',
            help=(
                f'Rebasado: la línea {usd_ghost_referencia_arg} arranca en el mismo valor que '
                'el precio ajustado del ticker y se grafica en el mismo eje; una divergencia sí '
                f'indica que el activo le ganó o le perdió al dólar {usd_ghost_referencia_arg}. '
                'Eje secundario: muestra el precio real en USD, pero al autoescalarse cada eje '
                'por separado, un cruce entre líneas no implica igualdad de valor.'
            )
        )
        usd_ghost_modo_arg = 'rebasado' if usd_ghost_modo_label.startswith('Rebasado') else 'absoluto'
    else:
        usd_ghost_modo_arg = 'rebasado'
    retorno_total_cupones_arg = st.checkbox(
        'Bonos: usar retorno total (cupones reinvertidos) en vez de precio limpio',
        value=False,
        key='retorno_total_cupones_arg',
        help=(
            'Precio limpio (default, destildado): resta del pasado el valor de los cupones '
            'por cobrar, para que el precio de hoy quede igual al de mercado. '
            'Retorno total (tildado): simula reinversión de cada cupón cobrado en el propio '
            'bono, sumando capital + income; el precio de hoy queda más alto que el de mercado.'
        )
    )
    metodo_cupones_arg = 'retorno_total' if retorno_total_cupones_arg else 'limpio'
    usd_ghost_real_arg = st.checkbox(
        'Deflactar la línea de USD por inflación de EE.UU. (dólares reales)',
        value=False,
        key='usd_ghost_real_arg',
        help='Solo tiene efecto si está tildada "Incluir línea fantasma con el precio en USD (MEP o CCL)".'
    )

    # Diccionarios para almacenar datos (for Argentine tab)
    stock_data_dict_nominal_arg = {}
    stock_data_dict_adjusted_arg = {}

    if tickers_input:
        stock_data_dict_nominal_arg, stock_data_dict_adjusted_arg, ticker_var_map = graficar_activos_ajustados(
            tickers_input=tickers_input,
            sma_period=sma_period,
            plot_start_date=plot_start_date,
            daily_cpi_serie=daily_cpi,
            data_source=data_source,
            moneda='ARS',
            is_percentage_mode=is_percentage_mode,
            show_percentage_from_recent=show_percentage_from_recent,
            use_log_scale=use_log_scale_arg,
            show_nominal_ghost=show_nominal_ghost_arg,
            siempre_ajustar=False,
            force_inflation=force_inflation_arg,
            plot_end_date=plot_end_date,
            sma_line_width=sma_line_width,
            data_line_width=data_line_width,
            show_usd_ghost=show_usd_ghost_arg,
            metodo_cupones=metodo_cupones_arg,
            daily_us_cpi_serie=daily_us_cpi,
            usd_en_terminos_reales=usd_ghost_real_arg,
            usd_ghost_modo=usd_ghost_modo_arg,
            usd_ghost_referencia=usd_ghost_referencia_arg,
        )

    st.divider()
    comparar_mep_ccl_arg = st.checkbox(
        'Comparar MEP vs CCL directamente (brecha cambiaria, sin pasar por ningún ticker)',
        value=False,
        key='comparar_mep_ccl_arg',
        help=(
            'A diferencia del ghost de arriba (que compara un ticker contra el dólar), acá se '
            'grafican MEP y CCL entre sí. Como ambos están en la misma unidad (pesos por '
            'dólar), es una comparación directa y válida en un solo eje, sin necesidad de '
            'rebasar nada.'
        )
    )
    if comparar_mep_ccl_arg:
        mep_ccl_real_arg = st.checkbox(
            'Deflactar MEP y CCL por inflación de EE.UU. (dólares reales)',
            value=False,
            key='mep_ccl_real_arg'
        )
        graficar_mep_vs_ccl(
            daily_mep_serie=daily_mep,
            daily_ccl_serie=daily_ccl,
            plot_start_date=plot_start_date,
            plot_end_date=plot_end_date,
            en_terminos_reales=mep_ccl_real_arg,
            daily_us_cpi_serie=daily_us_cpi,
        )

with tab3:
    st.subheader('Cálculos o Ratios Personalizados')

    st.markdown("""
        Esta pestaña es **independiente**: detecta los tickers dentro de la expresión y los descarga
        por su cuenta (usa la fuente de datos elegida en la barra lateral).

        **Ejemplo:** `META*(YPFD.BA / YPF)/20`

        **Instrucciones:**
        - Escribí los tickers tal cual se usan en la fuente de datos (con `.BA` si corresponde, o `^MERV`).
        - Operadores permitidos: `+`, `-`, `*`, `/`, `**`, paréntesis, y funciones/métodos de `pandas` (`mean()`, `max()`, etc.).
        - Tickers con guion (ej. `BRK-B`) no se detectan por la ambigüedad con la resta.
    """)

    custom_expression = st.text_input(
        'Ingresa una expresión personalizada usando tickers, operadores matemáticos y funciones:',
        placeholder='Por ejemplo: META*(YPFD.BA / YPF)/20',
        key='custom_expression_input'
    )

    # ←←← NUEVO CAMPO PARA TÍTULO PERSONALIZADO ←←←
    custom_title = st.text_input(
        'Título personalizado del gráfico (opcional):',
        placeholder='Dejar vacío para título automático',
        key='custom_title_input'
    )

    ajuste_modo_custom = st.radio(
        'Ajuste por inflación del resultado:',
        (
            'No ajustar (ratios / valores sin unidad)',
            'Ajustar por inflación (resultado en ARS)',
        ),
        index=0,
        key='ajuste_modo_custom',
        help=(
            'Un ratio entre dos precios en ARS (ej. ECOG.BA/METR.BA) no tiene unidad: la '
            'inflación se cancela, así que NO hay que ajustarlo (coincide con TradingView). '
            'Ajustá solo si la expresión devuelve un precio en pesos (ej. 2*GGAL.BA).'
        )
    )

    cust_start_date = st.date_input(
        'Fecha de inicio del gráfico:',
        min_value=daily_cpi.index.min().date(),
        max_value=daily_cpi.index.max().date(),
        value=(daily_cpi.index.max() - timedelta(days=365)).date(),
        key='custom_start_date_input'
    )
    cust_end_date = st.date_input(
        'Fecha de fin del gráfico:',
        min_value=cust_start_date,
        max_value=daily_cpi.index.max().date(),
        value=daily_cpi.index.max().date(),
        key='custom_end_date_input'
    )
    cust_show_pct = st.checkbox('Mostrar como variación porcentual desde el inicio', value=False, key='custom_show_pct')
    cust_show_pct_recent = st.checkbox('Mostrar como variación porcentual desde el valor más reciente', value=False, key='custom_show_pct_recent')
    cust_is_pct = cust_show_pct or cust_show_pct_recent
    if not cust_is_pct:
        cust_use_log = st.checkbox('Usar escala logarítmica en el eje Y', value=False, key='custom_use_log')
    else:
        cust_use_log = False
    cust_retorno_total = st.checkbox(
        'Bonos: usar retorno total (cupones reinvertidos) en vez de precio limpio',
        value=False, key='custom_retorno_total'
    )
    cust_metodo_cupones = 'retorno_total' if cust_retorno_total else 'limpio'

    if custom_expression:
        try:
            # ------------------------------------------------------------------
            # 1. Detectar tickers usados en la expresión y armar la expresión a evaluar
            # ------------------------------------------------------------------
            tokens = detectar_tickers_expresion(custom_expression)
            used_tickers = list(dict.fromkeys(tk for _, _, tk in tokens))
            used_ba_tickers = {tk for tk in used_tickers if tk.endswith('.BA')}

            transformed_expression = custom_expression
            for ini, fin, tk in sorted(tokens, key=lambda x: x[0], reverse=True):
                transformed_expression = (
                    transformed_expression[:ini] + nombre_variable_ticker(tk) + transformed_expression[fin:]
                )

            # ------------------------------------------------------------------
            # 2. Descarga propia + DataFrame combinado
            # ------------------------------------------------------------------
            end_download = cust_end_date + timedelta(days=1)
            series_nominales, faltantes = {}, []
            for tk in used_tickers:
                serie = obtener_serie_nominal(tk, cust_start_date, end_download, data_source, cust_metodo_cupones)
                if serie is None or serie.empty:
                    faltantes.append(tk)
                else:
                    series_nominales[nombre_variable_ticker(tk)] = serie

            if not used_tickers:
                st.error("No se detectó ningún ticker en la expresión.")
            elif faltantes:
                st.error(f"No se encontraron datos para: {', '.join(faltantes)}.")

            if faltantes or not series_nominales:
                combined_nominal_df = pd.DataFrame()
            else:
                # Unión de fechas (sin dropna global): cada expresión recorta solo con SUS tickers
                combined_nominal_df = pd.DataFrame(series_nominales)

            if combined_nominal_df.empty:
                if not faltantes and used_tickers:
                    st.error("No hay fechas en común entre todos los tickers de la expresión en el rango elegido.")
            else:
                # ------------------------------------------------------------------
                # 3. Evaluar expresión(es) — se admiten varias separadas por coma
                # ------------------------------------------------------------------
                exprs_orig = split_expresiones(custom_expression)
                exprs_trans = split_expresiones(transformed_expression)

                # ------------------------------------------------------------------
                # 4. Ajuste por inflación (solo si el usuario lo pide y hay algún .BA)
                # ------------------------------------------------------------------
                aplicar_ajuste_custom = bool(used_ba_tickers) and ajuste_modo_custom.startswith('Ajustar')
                factor_cpi = None
                if aplicar_ajuste_custom:
                    cpi_alineado = daily_cpi.reindex(combined_nominal_df.index).ffill().bfill()
                    factor_cpi = cpi_alineado.iloc[-1] / cpi_alineado

                series_finales = {}
                for ex_o, ex_t in zip(exprs_orig, exprs_trans):
                    # Rango propio: solo los tickers de esta expresión, sin fechas con NaN
                    vars_expr = list(dict.fromkeys(
                        nombre_variable_ticker(tk) for _, _, tk in detectar_tickers_expresion(ex_o)
                    ))
                    df_expr = combined_nominal_df[vars_expr].dropna()
                    if df_expr.empty:
                        st.warning(f"'{ex_o}': no hay fechas en común entre sus tickers en el rango elegido. Se omite.")
                        continue

                    resultado = df_expr.eval(ex_t, engine='python')
                    if not isinstance(resultado, pd.Series):
                        raise ValueError(f"'{ex_o}' no devuelve una serie de valores.")
                    if factor_cpi is not None:
                        resultado = (resultado * factor_cpi).dropna()
                    resultado = resultado.dropna()
                    if resultado.empty:
                        st.warning(f"'{ex_o}': el resultado no tiene datos válidos. Se omite.")
                        continue

                    # Aviso si la serie empieza bastante después del inicio pedido
                    inicio_real = resultado.index[0].date()
                    if (inicio_real - cust_start_date).days > 7:
                        st.warning(
                            f"'{ex_o}' tiene datos recién desde {inicio_real:%Y-%m-%d} "
                            f"(pediste desde {cust_start_date:%Y-%m-%d})."
                        )
                        if cust_show_pct:
                            st.caption(f"En '{ex_o}', el 0% corresponde a {inicio_real:%Y-%m-%d}, no es comparable con las demás líneas.")
                    series_finales[ex_o] = resultado

                if not series_finales:
                    raise ValueError("Ninguna expresión tiene datos para graficar.")

                # ------------------------------------------------------------------
                # 5. Gráfico
                # ------------------------------------------------------------------
                fig = go.Figure()

                # ── Trazas principales (una por expresión) ──
                series_plot = {}
                for k, (ex_o, serie) in enumerate(series_finales.items()):
                    if cust_is_pct:
                        if cust_show_pct_recent:
                            serie_p = ((serie.iloc[-1] / serie) - 1) * 100
                            serie_p = serie_p.clip(lower=-100)
                        else:
                            serie_p = (serie / serie.iloc[0] - 1) * 100
                    else:
                        serie_p = serie
                    series_plot[ex_o] = serie_p
                    nombre_traza = ex_o if len(ex_o) <= 40 else ex_o[:40] + '...'
                    fig.add_trace(go.Scatter(
                        x=serie_p.index,
                        y=serie_p,
                        mode='lines',
                        name=nombre_traza,
                        line=dict(color=colors[(len(colors) - 1 - k) % len(colors)], width=2),
                        hovertemplate=(
                            f'{nombre_traza}<br>Fecha: %{{x|%Y-%m-%d}}<br>'
                            + ('Variación: %{y:.2f}%' if cust_is_pct else
                               'Valor: %{y:.2f}' + (' ARS' if aplicar_ajuste_custom else ''))
                            + '<extra></extra>'
                        )
                    ))
                if cust_is_pct:
                    fig.add_hline(y=0, line=dict(color="rgba(255,0,0,0.5)", dash="dash"))

                # ── Eventos y splits (líneas sin texto fijo, info al pasar el mouse) ──
                y_top_custom = max(sp.max() for sp in series_plot.values())

                eventos_custom = [
                    (datetime.combine(e["date"], datetime.min.time()), e["description"])
                    for e in st.session_state.get("custom_events", []) if e["ticker"] in used_tickers
                ]
                add_marker_lines(fig, eventos_custom, "yellow", y_top_custom, "Eventos")

                splits_custom = [
                    (datetime.combine(s["date"], datetime.min.time()), f"Split {s['ratio']}:1")
                    for s in st.session_state.get("custom_splits", []) if s["ticker"] in used_tickers
                ]
                add_marker_lines(fig, splits_custom, "white", y_top_custom, "Splits", dash="dash")

                # ── Título (personalizado o automático) ──
                if custom_title.strip():
                    plot_title = custom_title.strip()
                else:
                    if cust_is_pct:
                        plot_title = 'Ratio / Cálculo Personalizado (%)'
                    else:
                        plot_title = (
                            'Ratio / Cálculo Personalizado Ajustado por Inflación'
                            if aplicar_ajuste_custom else
                            'Ratio / Cálculo Personalizado (nominal)'
                        )

                fig.update_layout(
                    title=dict(text=plot_title, font=dict(size=20, color=ms.TEXT_COLOR)),
                    xaxis_title=dict(text='Fecha', font=dict(size=14, color=ms.TEXT_COLOR)),
                    yaxis_title=dict(
                        text='Variación (%)' if cust_is_pct else (
                            'Valor Ajustado (ARS)' if aplicar_ajuste_custom else 'Valor'
                        ),
                        font=dict(size=14, color=ms.TEXT_COLOR)
                    ),
                    **plot_style
                )

                fig.update_yaxes(
                    type='log' if (not cust_is_pct and cust_use_log) else 'linear',
                    tickformat=',.2f',
                    ticksuffix='%' if cust_is_pct else ''
                )

                # Watermark
                fig.add_annotation(
                    text=ms.WATERMARK_TEXT,
                    xref="paper", yref="paper",
                    x=0.5, y=0.5,
                    showarrow=False,
                    font=dict(size=42, color=ms.PLOTLY_WATERMARK),
                    textangle=-30
                )

                st.plotly_chart(fig, use_container_width=True)

                # ── Gráfico gemelo Matplotlib/Seaborn ──
                es_pct_custom = cust_is_pct
                fig_mpl, ax_mpl = plt.subplots(figsize=(11, 5.5))
                for k, (ex_o, serie_m) in enumerate(series_plot.items()):
                    nombre_mpl = ex_o if len(ex_o) <= 40 else ex_o[:40] + '...'
                    ax_mpl.plot(
                        serie_m.index, serie_m,
                        color=colors[(len(colors) - 1 - k) % len(colors)], linewidth=data_line_width,
                        label=nombre_mpl
                    )
                if es_pct_custom:
                    ax_mpl.axhline(0, color='red', linewidth=1, linestyle='--', alpha=0.5)

                for dt, _ in eventos_custom:
                    ax_mpl.axvline(dt, color='yellow', linewidth=1, linestyle=':', alpha=0.7)
                for dt, _ in splits_custom:
                    ax_mpl.axvline(dt, color='white', linewidth=1, linestyle='--', alpha=0.7)

                _finalizar_grafico_mpl(
                    fig_mpl, ax_mpl, plot_title,
                    'Variación (%)' if es_pct_custom else (
                        'Valor Ajustado (ARS)' if aplicar_ajuste_custom else 'Valor'
                    ),
                    es_pct_custom,
                    (not es_pct_custom) and cust_use_log
                )
                st.pyplot(fig_mpl)
                plt.close(fig_mpl)

        except Exception as e:
            st.error(f"Error al evaluar la expresión: {e}")

with tab4:
    st.subheader('Comparación de Volatilidad Histórica Ajustada por Inflación y Precio Ajustado por Inflación (Argentina)')

    selected_ticker = st.text_input(
        'Ingresa una acción para analizar la volatilidad histórica (puede ser cualquier ticker):',
        placeholder='Por ejemplo: AAPL, AAPL.BA',
        key='selected_ticker_input'
    )

    vol_comparison_start_date = st.date_input(
        'Selecciona la fecha de inicio para la comparación:',
        min_value=daily_cpi.index.min().date(),
        max_value=daily_cpi.index.max().date(),
        value=(daily_cpi.index.max() - timedelta(days=365)).date(),
        key='vol_comparison_start_date_input'
    )

    vol_comparison_end_date = st.date_input(
        'Selecciona la fecha de fin para la comparación:',
        min_value=vol_comparison_start_date,
        max_value=daily_cpi.index.max().date(),
        value=daily_cpi.index.max().date(),
        key='vol_comparison_end_date_input'
    )

    volatility_window = st.number_input(
        'Selecciona el número de periodos para calcular la volatilidad histórica:',
        min_value=1,
        value=20,
        key='volatility_window_input'
    )

    if selected_ticker:
        ticker = selected_ticker.strip().upper()
        try:
            stock_data = descargar_datos(ticker, vol_comparison_start_date, vol_comparison_end_date, data_source)

            if not stock_data.empty:
                stock_data.index = pd.to_datetime(stock_data.index).tz_localize(None)
                stock_data = ajustar_precios_por_splits(stock_data, ticker)
                stock_data = ajustar_precios_por_cupones(stock_data, ticker, cashflows_bonos, daily_mep)

                if ticker.endswith('.BA'):
                    stock_data = stock_data.join(daily_cpi, how='left')
                    stock_data['Cumulative_Inflation'].ffill(inplace=True)
                    stock_data.dropna(subset=['Cumulative_Inflation'], inplace=True)
                    stock_data['Inflation_Adjusted_Close'] = stock_data['Close'] * (
                        stock_data['Cumulative_Inflation'].iloc[-1] / stock_data['Cumulative_Inflation']
                    )
                else:
                    stock_data['Inflation_Adjusted_Close'] = stock_data['Close']

                stock_data['Return_Adjusted'] = stock_data['Inflation_Adjusted_Close'].pct_change()
                stock_data['Volatility_Adjusted'] = stock_data['Return_Adjusted'].rolling(
                    window=volatility_window).std() * (252 ** 0.5)

                latest_volatility = stock_data['Volatility_Adjusted'].dropna().iloc[-1]
                st.write(f"**Volatilidad Histórica Ajustada por Inflación (ventana {volatility_window}):** {latest_volatility:.2%}")

                fig_vol = go.Figure()

                display_name = f'{ticker[:10]}...' if len(ticker) > 10 else ticker

                fig_vol.add_trace(
                    go.Scatter(
                        x=stock_data.index,
                        y=stock_data['Inflation_Adjusted_Close'],
                        mode='lines',
                        name=f'{display_name} Precio Ajustado',
                        line=dict(color=colors[0], width=1.5),
                        yaxis='y1',
                        hovertemplate='Fecha: %{x|%Y-%m-%d}<br>Precio: %{y:.2f} ARS<extra></extra>'
                    )
                )

                fig_vol.add_trace(
                    go.Scatter(
                        x=stock_data.index,
                        y=stock_data['Volatility_Adjusted'],
                        mode='lines',
                        name=f'{display_name} Volatilidad',
                        line=dict(color=colors[1], width=1.5),
                        yaxis='y2',
                        hovertemplate='Fecha: %{x|%Y-%m-%d}<br>Volatilidad: %{y:.2%}<extra></extra>'
                    )
                )

                splits_vol = [
                    (datetime.combine(s["date"], datetime.min.time()), f"Split {s['ratio']}:1")
                    for s in st.session_state.custom_splits if s["ticker"] == ticker
                ]
                add_marker_lines(
                    fig_vol, splits_vol, "white",
                    stock_data['Inflation_Adjusted_Close'].max(), f'{display_name} Splits', dash="dash"
                )

                fig_vol.add_annotation(
                    text=ms.WATERMARK_TEXT,
                    xref="paper", yref="paper",
                    x=0.02, y=0.02,
                    showarrow=False,
                    font=dict(size=24, color=ms.PLOTLY_WATERMARK)
                )

                fig_vol.update_layout(
                    title=dict(
                        text=f'Precio Ajustado por Inflación y Volatilidad Histórica de {display_name}',
                        font=dict(size=20, color=ms.TEXT_COLOR)
                    ),
                    xaxis_title=dict(text='Fecha', font=dict(size=14, color=ms.TEXT_COLOR)),
                    yaxis=dict(
                        title='Precio de Cierre Ajustado (ARS)',
                        titlefont=dict(color=ms.TEXT_COLOR, size=14),
                        tickfont=dict(color=ms.TEXT_COLOR),
                        tickformat=",.2f",
                        ticksuffix=" ARS"
                    ),
                    yaxis2=dict(
                        title='Volatilidad Histórica (Anualizada)',
                        titlefont=dict(color=ms.TEXT_COLOR, size=14),
                        tickfont=dict(color=ms.TEXT_COLOR),
                        tickformat=".2%",
                        overlaying='y',
                        side='right'
                    ),
                    **plot_style
                )

                st.plotly_chart(fig_vol)

            else:
                st.error(f"No se encontraron datos para el ticker {ticker}.")

        except Exception as e:
            st.error(f"Error al procesar los datos de volatilidad para {ticker}: {e}")
            logger.error(f"Error processing volatility data for {ticker}: {e}")

with tab5:
    st.subheader('Ajustadora de acciones por inflación (USA)')

    tickers_input_us = st.text_input(
        'Ingresa los tickers de acciones separados por comas (por ejemplo, AAPL, MSFT, META.BA):',
        key='tickers_input_us'
    )

    sma_period_us = st.number_input(
        'Ingresa el número de periodos para el SMA del primer ticker:',
        min_value=1,
        value=10,
        key='sma_period_input_us'
    )

    plot_start_date_us = st.date_input(
        'Selecciona la fecha de inicio para los datos mostrados en el gráfico:',
        min_value=daily_us_cpi.index.min().date(),
        max_value=daily_us_cpi.index.max().date(),
        value=(daily_us_cpi.index.max() - timedelta(days=365)).date(),
        key='plot_start_date_input_us'
    )

    plot_end_date_us = st.date_input(
        'Selecciona la fecha de fin para los datos mostrados en el gráfico:',
        min_value=plot_start_date_us,
        max_value=daily_us_cpi.index.max().date(),
        value=daily_us_cpi.index.max().date(),
        key='plot_end_date_input_us'
    )

    show_percentage_us = st.checkbox('Mostrar valores ajustados por inflación como porcentajes', value=False, key='show_percentage_us')
    show_percentage_from_recent_us = st.checkbox(
        'Mostrar valores ajustados por inflación como porcentajes desde el valor más reciente',
        value=False,
        key='show_percentage_from_recent_us'
    )

    is_percentage_mode_us = show_percentage_us or show_percentage_from_recent_us
    if not is_percentage_mode_us:
        use_log_scale_us = st.checkbox('Usar escala logarítmica en el eje Y', value=False, key='use_log_scale_us')
    else:
        use_log_scale_us = False

    show_nominal_ghost_us = st.checkbox(
        'Incluir línea fantasma con el valor nominal (sin ajustar por inflación)',
        value=False,
        key='show_nominal_ghost_us'
    )

    # Diccionarios para almacenar datos (for US tab)
    stock_data_dict_nominal_us = {}
    stock_data_dict_adjusted_us = {}

    if tickers_input_us:
        stock_data_dict_nominal_us, stock_data_dict_adjusted_us, ticker_var_map_us = graficar_activos_ajustados(
            tickers_input=tickers_input_us,
            sma_period=sma_period_us,
            plot_start_date=plot_start_date_us,
            daily_cpi_serie=daily_us_cpi,
            data_source=data_source,
            moneda='USD',
            is_percentage_mode=is_percentage_mode_us,
            show_percentage_from_recent=show_percentage_from_recent_us,
            use_log_scale=use_log_scale_us,
            show_nominal_ghost=show_nominal_ghost_us,
            siempre_ajustar=True,
            plot_end_date=plot_end_date_us,
            sma_line_width=sma_line_width,
            data_line_width=data_line_width,
        )
