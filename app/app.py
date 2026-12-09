import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from app import ui
from app.tabs import live, overview, part_b, part_c, part_d

st.set_page_config(page_title="Evolution vs Backpropagation", layout="wide")
st.markdown("<style>.block-container{padding-top:1.2rem;padding-bottom:1rem}h1{padding-top:0}</style>",
            unsafe_allow_html=True)
st.title("Evolution vs Backpropagation")
status = st.container()

tabs = st.tabs(["Overview", "Live comparison", "Part B", "Part C (2-2-2)", "Part D (step neurons)"])
for tab, module in zip(tabs, (overview, live, part_b, part_c, part_d)):
    with tab:
        module.show()

ui.process_pending(status)
