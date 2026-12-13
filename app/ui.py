import streamlit as st

from app.core import data
from app.core import plots
from app.core import runner

BUSY = "busy"
CHOOSE = "Choose a seed"
PIXELS_PER_INCH = 96
FIGURE_WIDTH = int(plots.MAX_WIDTH * PIXELS_PER_INCH)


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


def target():
    return float(csv("results/part_b/part_b_comparison.csv")[0]["target"])


def statement(text):
    st.markdown(f"##### {text}")


def headline(metrics):
    for column, (label, value) in zip(st.columns(3), metrics):
        column.metric(label, value)


def table(rows):
    st.table(rows, hide_index=True, width="content")


def show_png(png, width=FIGURE_WIDTH):
    with st.container(width=width):
        st.image(png, width="stretch")


def show_figure(figure):
    width = round(figure.get_size_inches()[0] * PIXELS_PER_INCH)
    show_png(plots.to_png(figure), width)


@st.cache_data
def static_png(name, *arguments):
    return plots.to_png(getattr(plots, name)(*arguments))


def show_static(name, *arguments):
    show_png(static_png(name, *arguments))


@st.cache_data
def padded_png(path):
    return plots.padded_png(path)


def saved_image(relative):
    source = data.path(relative)
    if source.exists():
        show_png(padded_png(str(source)))
    else:
        st.warning(f"A saved figure is missing: {source}")


def more_details():
    return st.expander("More details")


def busy():
    return st.session_state.get(BUSY, False)


def run_button(label, panel):
    pressed = st.button(label, key=f"{panel}_run", type="primary", disabled=busy())
    st.session_state.setdefault("slots", {})[panel] = st.empty()
    return pressed


def example_seed(panel, examples, limits):
    choice = st.radio("Which run?", [*examples, CHOOSE], key=f"{panel}_example", horizontal=True, disabled=busy())
    if choice != CHOOSE:
        return examples[choice]
    return int(st.number_input("Seed", *limits, key=f"{panel}_seed", width=160, disabled=busy()))


def request(panel, seed, jobs, timeout):
    st.session_state["pending"] = dict(panel=panel, seed=seed, jobs=jobs, timeout=timeout)
    st.session_state[BUSY] = True
    st.rerun()


def job_key(job):
    return tuple(sorted(job.items()))


def process_pending():
    pending = st.session_state.get("pending")
    if not pending:
        return
    runs = st.session_state.setdefault("runs", {})
    with st.session_state["slots"][pending["panel"]], st.spinner("Running in a separate process..."):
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
    st.caption(result.get("error", "unknown error"))


def live_figures(result, name):
    headline([("Validation accuracy", data.number(result["best_valid_accuracy"])), ("Cost", f"{result['cost']:,}"),
              ("Wall time", f"{result['seconds']:.1f} s")])
    points = guard(split)
    with st.container(horizontal=True):
        if points:
            show_figure(plots.boundary({"Decision boundary": result}, points))
        show_figure(plots.accuracy_curves({name: result}, target()))
