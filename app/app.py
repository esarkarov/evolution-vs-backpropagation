import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

import tab_live
import tab_overview
import tab_part_b
import tab_part_c
import tab_part_d

st.set_page_config(page_title="Evolution vs Backpropagation", layout="wide")
st.title("Evolution vs Backpropagation")
st.caption("Demo. Saved results are read from results/ and figures/. Live runs are demonstrations, not official results.")

tabs = st.tabs(["Overview", "Live comparison", "Part B", "Part C (2-2-2)", "Part D (step neurons)"])
for tab, module in zip(tabs, (tab_overview, tab_live, tab_part_b, tab_part_c, tab_part_d)):
    with tab:
        module.show()
