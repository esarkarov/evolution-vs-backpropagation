import streamlit as st

from app.core import data
from app.core import plots
from app.core import runner

BUSY = "busy"
FIGURE_WIDTH = 700
HALF_WIDTH = 600
SMALL_WIDTH = 330
LARGE_WIDTH = 900


@st.cache_data
def csv(relative):
    return data.read_csv(relative)


@st.cache_data
def kv(relative):
    return data.read_kv(relative)


@st.cache_data
def lines(relative):
    return data.report_lines(relative)


@st.cache_data
def history(relative):
    return data.history(relative)


@st.cache_data
def methods():
    return data.methods_table()


@st.cache_data
def split():
    return data.points()


def guard(function, *arguments):
    try:
        return function(*arguments)
    except FileNotFoundError as error:
        st.warning(f"A saved file is missing: {error.filename}. Restore it from the repository or run the "
                   "script that writes it.")
    except (KeyError, StopIteration, ValueError, IndexError) as error:
        st.warning(f"A saved file does not have the expected content ({error!r}).")
    return None


def table(rows):
    st.dataframe(rows, hide_index=True, width="stretch")


def show_figure(figure, width=FIGURE_WIDTH):
    pixels = plots.displayed_pixels(figure, width)
    st.image(plots.to_png(figure), width=pixels[0])


@st.cache_data
def static_png(name, *arguments):
    return plots.to_png(getattr(plots, name)(*arguments))


def show_static(name, *arguments, width=FIGURE_WIDTH):
    st.image(static_png(name, *arguments), width=width)


def saved_image(relative, width):
    target = data.path(relative)
    if target.exists():
        st.image(str(target), width=width)
    else:
        st.warning(f"A saved figure is missing: {target}")


def larger_view(relative):
    with st.expander("Larger view"):
        saved_image(relative, LARGE_WIDTH)


def busy():
    return st.session_state.get(BUSY, False)


def run_button(label, key):
    return st.button(label, key=key, disabled=busy())


def request(panel, seed, jobs, timeout):
    st.session_state["pending"] = dict(panel=panel, seed=seed, jobs=jobs, timeout=timeout)
    st.session_state[BUSY] = True
    st.rerun()


def job_key(job):
    return tuple(sorted(job.items()))


def process_pending(container):
    pending = st.session_state.get("pending")
    if not pending:
        return
    runs = st.session_state.setdefault("runs", {})
    with container, st.spinner("Running in a separate process..."):
        for job in pending["jobs"]:
            runs[job_key(job)] = runner.run_job(job, pending["timeout"])
    st.session_state.setdefault("shown", {})[pending["panel"]] = dict(seed=pending["seed"], jobs=pending["jobs"])
    st.session_state["pending"] = None
    st.session_state[BUSY] = False
    st.rerun()


def shown(panel):
    state = st.session_state.get("shown", {}).get(panel)
    if not state:
        return None
    runs = st.session_state.get("runs", {})
    return state["seed"], [runs[job_key(job)] for job in state["jobs"]]


def failure(result):
    st.error("The run did not finish. Try another seed.")
    with st.expander("Details"):
        st.write(result.get("error", "unknown error"))
