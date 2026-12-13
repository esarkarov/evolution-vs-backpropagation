import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from app import ui
from app.tabs import conclusion, live, overview, part_b, part_c, part_d

st.set_page_config(page_title="Evolution vs Backpropagation", layout="wide")
st.title("Evolution vs Backpropagation")

tabs = st.tabs(["Overview", "Live comparison", "Part B", "Part C (2-2-2)", "Part D (step neurons)",
                "Conclusion"])
for tab, module in zip(tabs, (overview, live, part_b, part_c, part_d, conclusion)):
    with tab:
        module.show()

ui.process_pending()
