import streamlit as st

from utils.inference import stop_usb_preview


class MultiApp:
    def __init__(self):
        self.apps = {}

    def add_app(self, title, func):
        self.apps[title] = func

    def run(self):
        page = st.sidebar.radio("Explorar proyecto", list(self.apps))
        if "Detector" not in page:
            stop_usb_preview()
        self.apps[page]()
