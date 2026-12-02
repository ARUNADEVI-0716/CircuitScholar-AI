"""Streamlit Community Cloud entry point."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st

from circuitscholar.cloud import AUTHOR, get_cloud_application
from streamlit_app import main

main(get_cloud_application)
with st.sidebar:
    st.markdown(
        f"Textbook excerpts © James M. Fiore, published via [dissidents]({AUTHOR}/books.htm), "
        "under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). "
        "Text is extracted, normalized and excerpted under the same license. "
        "Third-party materials retain their respective copyrights. "
        "The app does not reproduce textbook images or datasheet scans."
    )
