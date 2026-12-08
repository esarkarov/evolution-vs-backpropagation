import streamlit as st

import data
import runner


def guard(function, *arguments):
    try:
        return function(*arguments)
    except FileNotFoundError as error:
        st.warning(f"A saved file is missing: {error.filename}. Run the experiment script that writes it, "
                   "or restore the file from the repository.")
    except (KeyError, StopIteration) as error:
        st.warning(f"A saved file does not have the expected content ({error!r}).")
    return None


def table(rows):
    st.dataframe(rows, hide_index=True, use_container_width=True)


def image(relative, caption):
    target = data.path(relative)
    if target.exists():
        st.image(str(target), caption=caption)
    else:
        st.warning(f"A saved figure is missing: {target}")


def cached_run(job, timeout):
    key = ("run", tuple(sorted(job.items())))
    if key not in st.session_state:
        with st.spinner("Running in a separate process..."):
            st.session_state[key] = runner.run_job(job, timeout)
    return st.session_state[key]


def cached_result(job):
    return st.session_state.get(("run", tuple(sorted(job.items()))))
