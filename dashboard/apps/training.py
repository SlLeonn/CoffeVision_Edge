import streamlit as st
import pandas as pd
from utils.plots import results, chart, METRICS
from utils.paths import RUN

def app():
    st.title('Entrenamiento · evolución por época')
    try: df=results()
    except Exception as e: st.error(str(e)); return
    if df is None: st.info('Falta runs/yolo11n-baseline/results.csv.'); return
    epoch=st.select_slider('Época a inspeccionar',options=df.epoch.tolist(),value=df.epoch.iloc[-1]); r=df.loc[df.epoch==epoch].iloc[-1]
    for col,(k,v) in zip(st.columns(4),METRICS.items()):
        if k in r: col.metric(v,f'{r[k]:.2%}')
    st.caption('Indicadores de validación; no representan el test final.')
    chart(df,METRICS,'Métricas de validación','Valor (0–1)')
    for k,v in [('box','Localización'),('cls','Clasificación'),('dfl','Distribution focal loss')]: chart(df,{f'train/{k}_loss':'Entrenamiento',f'val/{k}_loss':'Validación'},v,'Loss')
    chart(df,{k:k for k in df if k.startswith('lr/')},'Tasa de aprendizaje','LR')
    p=RUN/'epoch-map.csv'
    if p.is_file():
        st.subheader("Replay AP por época")
        replay = pd.read_csv(p)
        st.dataframe(replay, width="stretch")
        if 'epoch' in replay: chart(replay,{k:k for k in replay if k!='epoch' and 'map' in k.lower()},'AP de replay','AP')
    else: st.info('Replay train/val AP pendiente de checkpoints intermedios.')
    with st.expander("Datos originales"):
        st.dataframe(df, width="stretch")
        st.download_button("Descargar CSV", df.to_csv(index=False), "results.csv", "text/csv")
