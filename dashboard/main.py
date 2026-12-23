import streamlit as st
import sys
from utils.paths import ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from multiapp import MultiApp
from apps import home, dataset, model, training, evaluation, detector, benchmark
st.set_page_config(page_title="CoffeeVision Edge", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
.block-container {max-width:1320px;padding-top:3.4rem;padding-bottom:3rem;}
[data-testid="stMetric"] {background:#fffdf6;border:1px solid #d7dfcf;border-radius:16px;padding:16px;box-shadow:0 3px 12px #24422a09;}
[data-testid="stSidebar"] {border-right:1px solid #cdd9c7;}
[data-testid="stSidebar"] h1 {font-size:1.65rem;letter-spacing:-.04em;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:.45rem;}
h1,h2,h3 {letter-spacing:-.035em;}
.cv-brand {font-size:.72rem;letter-spacing:.16em;font-weight:700;color:#52714c;}
.cv-hero {background:#204633;color:#fff9e9;border-radius:20px;padding:30px;margin:0 0 20px;}
.cv-hero h1 {color:#fff9e9;font-size:clamp(2rem,4vw,3.4rem);margin:6px 0 12px;line-height:1.1;}
.cv-hero p {color:#e5eddb;max-width:760px;line-height:1.6;}
.cv-hero .cv-brand {color:#c4d69e;}
.cv-section {font-size:.75rem;letter-spacing:.12em;color:#52714c;font-weight:700;}
</style>""", unsafe_allow_html=True)
st.sidebar.markdown('<div class="cv-brand">AGRICULTURA DE PRECISIÓN</div>',unsafe_allow_html=True)
st.sidebar.title('CoffeeVision Edge')
st.sidebar.caption('Visión artificial al servicio del café · v0.2')
app=MultiApp()
for title,module in [('01 · Inicio',home),('02 · Dataset',dataset),('03 · Modelo YOLO',model),('04 · Entrenamiento',training),('05 · Evaluación',evaluation),('06 · Detector',detector),('07 · Benchmark Edge',benchmark)]: app.add_app(title,module.app)
app.run()
st.sidebar.divider()
st.sidebar.caption('Procesamiento digital de imágenes · Prototipo experimental')
with st.sidebar.expander('Información técnica'): st.code(str(ROOT))
