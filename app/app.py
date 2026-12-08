import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

import tab_live
import tab_overview
import tab_part_b
import tab_part_c
import tab_part_d
import ui

st.set_page_config(page_title="Evolution vs Backpropagation", layout="wide")
st.markdown("<style>.block-container{padding-top:1.2rem;padding-bottom:1rem}h1{padding-top:0}</style>",
            unsafe_allow_html=True)
st.title("Evolution vs Backpropagation")
status = st.container()

tabs = st.tabs(["Overview", "Live comparison", "Part B", "Part C (2-2-2)", "Part D (step neurons)"])
for tab, module in zip(tabs, (tab_overview, tab_live, tab_part_b, tab_part_c, tab_part_d)):
    with tab:
        module.show()

ui.process_pending(status)
