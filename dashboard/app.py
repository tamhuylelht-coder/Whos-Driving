"""Who's Driving? An interactive dashboard, made of the files in frontend/ and the numbers prepared by backend/results.py.

Run from the project root: dashboard/.venv/Scripts/python -m streamlit run dashboard/app.py
"""

from pathlib import Path

import streamlit as st

from backend import results

FRONTEND = Path(__file__).resolve().parent / "frontend"

st.set_page_config(page_title="Who’s Driving?", page_icon=":material/sports_motorsports:", layout="wide")


@st.cache_data
def prepare():
    scripts = [*sorted(FRONTEND.glob("shared/*.js")), *sorted(FRONTEND.glob("views/*.js")), FRONTEND / "main.js"]
    helmet, car = ((FRONTEND / "images" / f"{name}.svg").read_text(encoding="utf-8") for name in ("helmet", "car"))
    return (*((FRONTEND / name).read_text(encoding="utf-8") for name in ("page.html", "style.css")),
            "\n".join(p.read_text(encoding="utf-8") for p in scripts), {**results.build(), "helmet": helmet.replace("<svg", '<svg class="helmet"', 1), "car": car})


html, css, js, data = prepare()
show = st.components.v2.component("whos_driving", html=html, css=css, js=js)
show(data=data, key="dashboard")
