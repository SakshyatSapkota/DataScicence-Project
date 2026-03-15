

# ── INSTALL CHECK ──────────────────────────────────────────────────────────
import subprocess, sys

def install(pkg):
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg, '-q'])

for pkg in ['dash', 'plotly', 'pandas', 'numpy', 'scikit-learn']:
    try:
        __import__(pkg.replace('-','_'))
    except ImportError:
        print(f"Installing {pkg}...")
        install(pkg)

# ── IMPORTS ────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings('ignore')

import numpy  as np
import pandas as pd

import dash
from dash import dcc, html, Input, Output, dash_table
import plotly.graph_objects as go
import plotly.express       as px
from plotly.subplots import make_subplots

from sklearn.linear_model    import Ridge
from sklearn.ensemble        import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model    import LinearRegression
from sklearn.metrics         import mean_absolute_error, mean_squared_error, r2_score

print("=" * 60)
print("  COFFEE SALES FORECASTING DASHBOARD")
print("  Apex College | Sakshyat Sapkota & Prakash Neupane")
print("=" * 60)


# SECTION 1 — GENERATE DATASET  (same logic as coffee_forecasting.py)

print("\n[1/4] Generating dataset...")
np.random.seed(42)

dates = pd.date_range('2022-01-01', '2024-12-31', freq='D')
n     = len(dates)

festival_dates = []
for y in [2022, 2023, 2024]:
    festival_dates += pd.date_range(f'{y}-10-02', periods=10).tolist()
    festival_dates += pd.date_range(f'{y}-10-23', periods=5).tolist()
    festival_dates += pd.date_range(f'{y}-03-17', periods=2).tolist()
    festival_dates += [pd.Timestamp(f'{y}-04-14')]
    festival_dates += [pd.Timestamp(f'{y}-12-25')]
festival_set = {d.date() for d in festival_dates}

df = pd.DataFrame({'date': dates})
df['day_of_week']  = df['date'].dt.dayofweek
df['month']        = df['date'].dt.month
df['year']         = df['date'].dt.year
df['day_of_year']  = df['date'].dt.dayofyear
df['week_of_year'] = df['date'].dt.isocalendar().week.astype(int)
df['is_weekend']   = (df['day_of_week'] >= 5).astype(int)
df['is_festival']  = df['date'].dt.date.isin(festival_set).astype(int)

temp_base         = 15 + 10 * np.sin(2*np.pi*(df['day_of_year'] - 90) / 365)
df['temperature'] = np.clip(temp_base + np.random.normal(0, 3, n), 2, 35)
rain_prob         = 0.05 + 0.45 * np.clip(np.sin(2*np.pi*(df['day_of_year']-150)/365), 0, 1)
df['rainfall_mm'] = np.random.exponential(5, n) * (np.random.random(n) < rain_prob)
df['humidity']    = np.clip(50 + 30*np.sin(2*np.pi*(df['day_of_year']-160)/365)
                            + np.random.normal(0, 8, n), 20, 95)

seasonal = 80 + 20 * np.sin(2*np.pi*(df['day_of_year'] - 270) / 365)
sales    = seasonal.copy()
sales   += df['is_weekend'].values * 30
sales   += df['is_festival'].values * 55
sales   -= 0.8 * np.maximum(df['temperature'].values - 25, 0)
sales   += 0.5 * np.maximum(20 - df['temperature'].values, 0)
sales   -= 0.3 * df['rainfall_mm'].values
sales    = np.maximum(sales + np.random.normal(0, 12, n), 10)
df['cups_sold']   = sales.round().astype(int)
df['revenue_npr'] = (df['cups_sold'] * np.random.uniform(140, 165, n)).round(2)

# Clean
for col in ['cups_sold', 'temperature', 'rainfall_mm', 'humidity']:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR    = Q3 - Q1
    df     = df[(df[col] >= Q1-1.5*IQR) & (df[col] <= Q3+1.5*IQR)]

df = df.sort_values('date').reset_index(drop=True)
print(f"   Dataset: {len(df)} records | {df['cups_sold'].min()}–{df['cups_sold'].max()} cups/day")


# SECTION 2 — FEATURE ENGINEERING & TRAINING

print("[2/4] Feature engineering & training models...")

df['lag1']             = df['cups_sold'].shift(1)
df['lag7']             = df['cups_sold'].shift(7)
df['lag14']            = df['cups_sold'].shift(14)
df['rolling7']         = df['cups_sold'].shift(1).rolling(7).mean()
df['rolling30']        = df['cups_sold'].shift(1).rolling(30).mean()
df['temp_squared']     = df['temperature'] ** 2
df['temp_x_rainfall']  = df['temperature'] * df['rainfall_mm']
df['weekend_festival'] = df['is_weekend'] * df['is_festival']
df['revenue_per_cup']  = df['revenue_npr'] / df['cups_sold']

FEATURES = ['day_of_week','month','year','is_weekend','is_festival',
            'temperature','rainfall_mm','humidity',
            'lag1','lag7','lag14','rolling7','rolling30',
            'temp_squared','temp_x_rainfall','weekend_festival']

df_model = df.dropna().copy()
X, y     = df_model[FEATURES], df_model['cups_sold']
split    = int(len(X) * 0.80)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]
dates_test      = df_model['date'].iloc[split:]

MODELS = {
    'Linear Regression':  LinearRegression(),
    'Ridge Regression':   Ridge(alpha=1.0),
    'Random Forest':      RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1),
    'Gradient Boosting':  GradientBoostingRegressor(n_estimators=200, max_depth=5,
                                                     learning_rate=0.05, random_state=42),
}

results, preds = {}, {}
for name, model in MODELS.items():
    model.fit(X_train, y_train)
    yp = model.predict(X_test)
    preds[name] = yp
    results[name] = {
        'MAE':      round(mean_absolute_error(y_test, yp), 2),
        'RMSE':     round(np.sqrt(mean_squared_error(y_test, yp)), 2),
        'R²':       round(r2_score(y_test, yp), 4),
        'MAPE(%)':  round(np.mean(np.abs((y_test.values-yp)/y_test.values))*100, 2),
    }
    print(f"   {name:25s} MAE={results[name]['MAE']:6.2f}  R²={results[name]['R²']:.4f}")

BEST = min(results, key=lambda k: results[k]['RMSE'])
best_model = MODELS[BEST]
print(f"   ✓ Best: {BEST}")


# SECTION 3 — 30-DAY FORECAST
print("[3/4] Generating 30-day forecast...")

history        = list(df_model['cups_sold'].values)
forecast_dates = pd.date_range(df['date'].max() + pd.Timedelta(days=1), periods=30)
fc_preds       = []

for fd in forecast_dates:
    row = {
        'day_of_week':      fd.dayofweek,
        'month':            fd.month,
        'year':             fd.year,
        'is_weekend':       int(fd.dayofweek >= 5),
        'is_festival':      int(fd.date() in festival_set),
        'temperature':      15 + 10*np.sin(2*np.pi*(fd.dayofyear-90)/365),
        'rainfall_mm':      2.0,
        'humidity':         55.0,
        'lag1':             history[-1],
        'lag7':             history[-7],
        'lag14':            history[-14],
        'rolling7':         np.mean(history[-7:]),
        'rolling30':        np.mean(history[-30:]),
    }
    row['temp_squared']     = row['temperature']**2
    row['temp_x_rainfall']  = row['temperature'] * row['rainfall_mm']
    row['weekend_festival'] = row['is_weekend'] * row['is_festival']
    fc = max(int(round(best_model.predict(pd.DataFrame([row]))[0])), 10)
    fc_preds.append(fc)
    history.append(fc)

fc_df = pd.DataFrame({'date': forecast_dates, 'predicted_cups': fc_preds})


# SECTION 4 — BUILD DASHBOARD

print("[4/4] Building dashboard...")


BG      = '#0D1B2A'
CARD_BG = '#1A2E40'
BLUE    = '#2E75B6'
TEAL    = '#048A81'
ORANGE  = '#EFA00B'
RED     = '#CC2936'
WHITE   = '#FFFFFF'
LGRAY   = '#AABBCC'

def kpi_card(title, value, color):
    return html.Div([
        html.P(value, style={'fontSize':'28px','fontWeight':'bold',
                             'color': color,'margin':'0','textAlign':'center'}),
        html.P(title, style={'fontSize':'11px','color':LGRAY,
                             'margin':'4px 0 0','textAlign':'center'}),
    ], style={
        'backgroundColor': CARD_BG,
        'border': f'2px solid {color}',
        'borderRadius': '10px',
        'padding': '16px 10px',
        'flex': '1',
        'minWidth': '130px',
    })

app = dash.Dash(__name__, title='☕ Coffee Forecasting Dashboard')
app.layout = html.Div(style={'backgroundColor': BG, 'minHeight':'100vh',
                              'fontFamily':'Arial, sans-serif', 'padding':'20px'}, children=[

    
    html.Div([
        html.H1('☕ Coffee Sales Forecasting System',
                style={'color': WHITE, 'textAlign':'center', 'margin':'0',
                       'fontSize':'28px', 'fontWeight':'bold'}),
        html.P('Apex College  |  Sakshyat Sapkota & Prakash Neupane  |  2025',
               style={'color': LGRAY, 'textAlign':'center', 'margin':'4px 0 20px'}),
    ]),

    
    html.Div([
        kpi_card('Total Records',      f"{len(df):,}",                     BLUE),
        kpi_card('Avg Daily Sales',    f"{df['cups_sold'].mean():.0f} cups", TEAL),
        kpi_card('Festival Uplift',    f"+{round((df[df.is_festival==1].cups_sold.mean()/df[df.is_festival==0].cups_sold.mean()-1)*100)}%", RED),
        kpi_card('Best Model',         BEST.replace(' Regression',''),     ORANGE),
        kpi_card('Best R²',            str(results[BEST]['R²']),           BLUE),
        kpi_card('Jan 2025 Forecast',  f"{int(np.mean(fc_preds))} cups/day", TEAL),
    ], style={'display':'flex','gap':'12px','marginBottom':'20px','flexWrap':'wrap'}),

    
    dcc.Tabs(id='tabs', value='tab-overview', style={'marginBottom':'10px'},
             children=[
        dcc.Tab(label='📊 Overview',    value='tab-overview',
                style={'backgroundColor':CARD_BG,'color':LGRAY,'borderRadius':'6px 6px 0 0'},
                selected_style={'backgroundColor':BLUE,'color':WHITE,'fontWeight':'bold'}),
        dcc.Tab(label='🔍 EDA',         value='tab-eda',
                style={'backgroundColor':CARD_BG,'color':LGRAY,'borderRadius':'6px 6px 0 0'},
                selected_style={'backgroundColor':BLUE,'color':WHITE,'fontWeight':'bold'}),
        dcc.Tab(label='🤖 ML Models',   value='tab-models',
                style={'backgroundColor':CARD_BG,'color':LGRAY,'borderRadius':'6px 6px 0 0'},
                selected_style={'backgroundColor':BLUE,'color':WHITE,'fontWeight':'bold'}),
        dcc.Tab(label='🔮 Forecast',    value='tab-forecast',
                style={'backgroundColor':CARD_BG,'color':LGRAY,'borderRadius':'6px 6px 0 0'},
                selected_style={'backgroundColor':BLUE,'color':WHITE,'fontWeight':'bold'}),
        dcc.Tab(label='📋 Data Table',  value='tab-data',
                style={'backgroundColor':CARD_BG,'color':LGRAY,'borderRadius':'6px 6px 0 0'},
                selected_style={'backgroundColor':BLUE,'color':WHITE,'fontWeight':'bold'}),
    ]),

    html.Div(id='tab-content'),
])


def chart_layout(fig, title=''):
    fig.update_layout(
        title=dict(text=title, font=dict(color=WHITE, size=14)),
        paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
        font=dict(color=LGRAY, family='Arial'),
        margin=dict(l=50, r=20, t=50, b=40),
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color=LGRAY)),
        xaxis=dict(gridcolor='#1E3A50', showgrid=True),
        yaxis=dict(gridcolor='#1E3A50', showgrid=True),
    )
    return fig

def card(children, style={}):
    base = {'backgroundColor':CARD_BG,'borderRadius':'10px',
            'padding':'16px','marginBottom':'16px'}
    base.update(style)
    return html.Div(children, style=base)


@app.callback(Output('tab-content','children'), Input('tabs','value'))
def render_tab(tab):

    
    if tab == 'tab-overview':
        # Full time series
        fig_ts = go.Figure()
        for yr, col in zip([2022,2023,2024],[BLUE, TEAL, ORANGE]):
            sub = df[df['year']==yr]
            fig_ts.add_trace(go.Scatter(
                x=sub['date'], y=sub['cups_sold'].rolling(7).mean(),
                name=str(yr), line=dict(color=col, width=2)))
            fest = sub[sub['is_festival']==1]
            fig_ts.add_trace(go.Scatter(
                x=fest['date'], y=fest['cups_sold'],
                mode='markers', name=f'{yr} Festival',
                marker=dict(color=RED, size=7, symbol='star'),
                showlegend=(yr==2022)))
        chart_layout(fig_ts, '3-Year Daily Sales with Festival Markers')

        # Monthly heatmap
        pivot = df.pivot_table('cups_sold','month','year','mean')
        fig_heat = go.Figure(go.Heatmap(
            z=pivot.values, x=[str(y) for y in pivot.columns],
            y=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][:len(pivot)],
            colorscale='YlOrRd', text=pivot.values.round(0),
            texttemplate='%{text:.0f}', showscale=True))
        chart_layout(fig_heat, 'Monthly Average Sales Heatmap')

        return html.Div([
            card(dcc.Graph(figure=fig_ts,  config={'displayModeBar':False})),
            card(dcc.Graph(figure=fig_heat, config={'displayModeBar':False})),
        ])

    
    elif tab == 'tab-eda':
        # Dropdown selector
        controls = html.Div([
            html.Label('Select Chart:', style={'color':WHITE,'fontWeight':'bold'}),
            dcc.Dropdown(
                id='eda-select',
                options=[
                    {'label':'Weekend vs Weekday Sales',   'value':'weekend'},
                    {'label':'Festival vs Regular Day',    'value':'festival'},
                    {'label':'Temperature vs Sales',       'value':'temp'},
                    {'label':'Rainfall vs Sales',          'value':'rain'},
                    {'label':'Sales Distribution',         'value':'dist'},
                    {'label':'Day of Week Patterns',       'value':'dow'},
                    {'label':'Correlation Heatmap',        'value':'corr'},
                ],
                value='weekend',
                style={'backgroundColor':CARD_BG,'color':WHITE},
                className='dark-dropdown'
            )
        ], style={'marginBottom':'16px'})

        return html.Div([
            card(controls),
            html.Div(id='eda-chart'),
        ])


    elif tab == 'tab-models':
        # Model selector
        model_select = html.Div([
            html.Label('Compare Model:', style={'color':WHITE,'fontWeight':'bold','marginRight':'12px'}),
            dcc.RadioItems(
                id='model-select',
                options=[{'label': f'  {m}', 'value': m} for m in MODELS],
                value=BEST,
                inline=True,
                style={'color':WHITE}
            )
        ], style={'marginBottom':'16px'})

        # Metrics comparison bar chart
        metric_fig = make_subplots(rows=1, cols=3,
                                   subplot_titles=['MAE (lower=better)',
                                                   'RMSE (lower=better)',
                                                   'R² (higher=better)'])
        colors4 = [BLUE, TEAL, ORANGE, RED]
        model_names = list(results.keys())
        short = ['Linear\nReg.', 'Ridge\nReg.', 'Random\nForest', 'Gradient\nBoosting']

        for i, metric in enumerate(['MAE','RMSE','R²']):
            vals = [results[m][metric] for m in model_names]
            metric_fig.add_trace(go.Bar(
                x=short, y=vals, marker_color=colors4,
                text=[f'{v:.4f}' if metric=='R²' else f'{v:.2f}' for v in vals],
                textposition='outside', showlegend=False,
                name=metric), row=1, col=i+1)
        metric_fig.update_layout(
            paper_bgcolor=CARD_BG, plot_bgcolor=CARD_BG,
            font=dict(color=LGRAY), height=350,
            margin=dict(l=40,r=20,t=60,b=40))
        metric_fig.update_xaxes(gridcolor='#1E3A50')
        metric_fig.update_yaxes(gridcolor='#1E3A50')

        # Metrics table
        table_data = [{'Model': m, 'MAE': r['MAE'], 'RMSE': r['RMSE'],
                       'R²': r['R²'], 'MAPE(%)': r['MAPE(%)'],
                       'Best?': '✅ BEST' if m == BEST else ''}
                      for m, r in results.items()]

        tbl = dash_table.DataTable(
            data=table_data,
            columns=[{'name':c,'id':c} for c in ['Model','MAE','RMSE','R²','MAPE(%)','Best?']],
            style_table={'backgroundColor':CARD_BG},
            style_header={'backgroundColor':'#2E75B6','color':WHITE,
                          'fontWeight':'bold','textAlign':'center'},
            style_cell={'backgroundColor':CARD_BG,'color':WHITE,
                        'textAlign':'center','padding':'10px',
                        'border':'1px solid #1E3A50'},
            style_data_conditional=[
                {'if':{'filter_query':'{Best?} = "✅ BEST"'},
                 'backgroundColor':'#1A3A20','color':'#90EE90'}
            ]
        )

        return html.Div([
            card(dcc.Graph(figure=metric_fig, config={'displayModeBar':False})),
            card(tbl),
            card([model_select, html.Div(id='model-pred-chart')]),
        ])

    elif tab == 'tab-forecast':
        hist60  = df_model.tail(60)
        fig_fc  = go.Figure()
        fig_fc.add_trace(go.Scatter(
            x=hist60['date'], y=hist60['cups_sold'],
            name='Historical (last 60 days)',
            line=dict(color=BLUE, width=2),
            fill='tozeroy', fillcolor='rgba(46,117,182,0.1)'))
        fig_fc.add_trace(go.Scatter(
            x=fc_df['date'], y=fc_df['predicted_cups'],
            name='30-Day Forecast',
            line=dict(color=RED, width=3, dash='dash')))
        fig_fc.add_trace(go.Scatter(
            x=list(fc_df['date']) + list(fc_df['date'])[::-1],
            y=[v*1.12 for v in fc_df['predicted_cups']] +
              [max(v*0.88,0) for v in fc_df['predicted_cups']][::-1],
            fill='toself', fillcolor='rgba(204,41,54,0.15)',
            line=dict(color='rgba(0,0,0,0)'), name='±12% Confidence'))
        chart_layout(fig_fc, f'30-Day Sales Forecast (Jan 2025) — {BEST}')
        fig_fc.add_vline(x=str(df['date'].max()), line_dash='dot',
                         line_color=LGRAY, annotation_text='Forecast Start')

        # Forecast table
        fc_table = dash_table.DataTable(
            data=[{'Date': str(r['date'].date()),
                   'Predicted Cups': r['predicted_cups'],
                   'Day Type': 'Weekend' if pd.Timestamp(r['date']).dayofweek >= 5 else 'Weekday'}
                  for _, r in fc_df.iterrows()],
            columns=[{'name':c,'id':c} for c in ['Date','Predicted Cups','Day Type']],
            style_table={'backgroundColor':CARD_BG, 'maxHeight':'300px', 'overflowY':'auto'},
            style_header={'backgroundColor':BLUE,'color':WHITE,'fontWeight':'bold','textAlign':'center'},
            style_cell={'backgroundColor':CARD_BG,'color':WHITE,'textAlign':'center',
                        'padding':'8px','border':'1px solid #1E3A50'},
        )

        return html.Div([
            card(dcc.Graph(figure=fig_fc, config={'displayModeBar':False})),
            card([
                html.H4('January 2025 Daily Forecast', style={'color':WHITE}),
                fc_table
            ]),
        ])

    elif tab == 'tab-data':
        sample = df[['date','cups_sold','revenue_npr','temperature','rainfall_mm',
                     'humidity','is_weekend','is_festival']].tail(100).copy()
        sample['date'] = sample['date'].astype(str)
        sample = sample.round(2)

        tbl = dash_table.DataTable(
            data=sample.to_dict('records'),
            columns=[{'name':c,'id':c} for c in sample.columns],
            page_size=20,
            sort_action='native',
            filter_action='native',
            style_table={'backgroundColor':CARD_BG, 'overflowX':'auto'},
            style_header={'backgroundColor':BLUE,'color':WHITE,
                          'fontWeight':'bold','textAlign':'center'},
            style_cell={'backgroundColor':CARD_BG,'color':WHITE,
                        'textAlign':'center','padding':'8px',
                        'border':'1px solid #1E3A50','minWidth':'100px'},
            style_data_conditional=[
                {'if':{'filter_query':'{is_festival} = 1'},
                 'backgroundColor':'#3A1A1A','color':'#FF9999'},
                {'if':{'filter_query':'{is_weekend} = 1'},
                 'backgroundColor':'#1A2A3A','color':'#99CCFF'},
            ]
        )
        return html.Div([
            card([
                html.P('🔴 Red rows = Festival days  |  🔵 Blue rows = Weekend days',
                       style={'color':LGRAY,'marginBottom':'12px'}),
                tbl
            ])
        ])



@app.callback(Output('eda-chart','children'), Input('eda-select','value'))
def update_eda(selection):

    if selection == 'weekend':
        cats  = ['Weekday', 'Weekend']
        avgs  = [df[df.is_weekend==0].cups_sold.mean(), df[df.is_weekend==1].cups_sold.mean()]
        fig   = go.Figure(go.Bar(x=cats, y=avgs, marker_color=[BLUE, RED],
                                  text=[f'{v:.1f}' for v in avgs],
                                  textposition='outside'))
        chart_layout(fig, 'Average Sales: Weekday vs Weekend')
        return card(dcc.Graph(figure=fig, config={'displayModeBar':False}))

    elif selection == 'festival':
        cats = ['Regular Day', 'Festival Day']
        avgs = [df[df.is_festival==0].cups_sold.mean(), df[df.is_festival==1].cups_sold.mean()]
        fig  = go.Figure(go.Bar(x=cats, y=avgs, marker_color=[BLUE, RED],
                                 text=[f'{v:.1f}' for v in avgs],
                                 textposition='outside'))
        chart_layout(fig, 'Average Sales: Festival vs Regular Day')
        return card(dcc.Graph(figure=fig, config={'displayModeBar':False}))

    elif selection == 'temp':
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df['temperature'], y=df['cups_sold'],
            mode='markers', marker=dict(color=df['is_festival'],
                                         colorscale='RdBu', size=4, opacity=0.5),
            name='Daily Sales'))
        # Trend line
        z = np.polyfit(df['temperature'], df['cups_sold'], 2)
        p = np.poly1d(z)
        tx = np.linspace(df['temperature'].min(), df['temperature'].max(), 200)
        fig.add_trace(go.Scatter(x=tx, y=p(tx), name='Trend',
                                  line=dict(color=ORANGE, width=3)))
        chart_layout(fig, 'Temperature vs Sales (colour = festival day)')
        fig.update_xaxes(title_text='Temperature (°C)')
        fig.update_yaxes(title_text='Cups Sold')
        return card(dcc.Graph(figure=fig, config={'displayModeBar':False}))

    elif selection == 'rain':
        fig = px.scatter(df, x='rainfall_mm', y='cups_sold',
                          color='is_festival', opacity=0.5,
                          color_continuous_scale='RdBu',
                          trendline='lowess')
        chart_layout(fig, 'Rainfall vs Sales')
        return card(dcc.Graph(figure=fig, config={'displayModeBar':False}))

    elif selection == 'dist':
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=df[df.is_weekend==0]['cups_sold'],
                                    name='Weekday', marker_color=BLUE, opacity=0.7))
        fig.add_trace(go.Histogram(x=df[df.is_weekend==1]['cups_sold'],
                                    name='Weekend', marker_color=RED,  opacity=0.7))
        fig.update_layout(barmode='overlay')
        chart_layout(fig, 'Sales Distribution: Weekday vs Weekend')
        return card(dcc.Graph(figure=fig, config={'displayModeBar':False}))

    elif selection == 'dow':
        dow_avg = df.groupby('day_of_week')['cups_sold'].mean()
        days    = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
        colors  = [RED if i>=5 else BLUE for i in range(7)]
        fig     = go.Figure(go.Bar(x=days, y=dow_avg.values,
                                    marker_color=colors,
                                    text=dow_avg.values.round(1),
                                    textposition='outside'))
        chart_layout(fig, 'Average Sales by Day of Week')
        return card(dcc.Graph(figure=fig, config={'displayModeBar':False}))

    elif selection == 'corr':
        cols = ['cups_sold','temperature','rainfall_mm','humidity',
                'is_weekend','is_festival','month','revenue_per_cup']
        corr = df[cols].corr().round(2)
        fig  = go.Figure(go.Heatmap(
            z=corr.values, x=cols, y=cols,
            colorscale='RdBu', zmid=0,
            text=corr.values, texttemplate='%{text:.2f}'))
        chart_layout(fig, 'Correlation Heatmap')
        fig.update_layout(height=500)
        return card(dcc.Graph(figure=fig, config={'displayModeBar':False}))


@app.callback(Output('model-pred-chart','children'), Input('model-select','value'))
def update_model_chart(model_name):
    yp  = preds[model_name]
    idx = range(min(120, len(y_test)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(dates_test)[:120], y=y_test.values[:120],
                              name='Actual', line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=list(dates_test)[:120], y=yp[:120],
                              name='Predicted', line=dict(color=RED, width=2, dash='dash')))
    r = results[model_name]
    chart_layout(fig, f'{model_name} — Actual vs Predicted  |  '
                      f'MAE={r["MAE"]}  R²={r["R²"]}')
    return dcc.Graph(figure=fig, config={'displayModeBar':False})



if __name__ == '__main__':
    print("\n" + "="*60)
    print("  ✅ Dashboard ready!")
    print("  👉 Open your browser and go to:")
    print("     http://127.0.0.1:8050")
    print("  Press Ctrl+C to stop")
    print("="*60 + "\n")
    app.run(debug=False, port=8050)
