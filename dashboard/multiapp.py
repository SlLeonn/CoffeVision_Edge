import streamlit as st
class MultiApp:
    def __init__(self): self.apps = {}
    def add_app(self, title, func): self.apps[title] = func
    def run(self):
        page = st.sidebar.radio('Explorar proyecto', list(self.apps))
        self.apps[page]()
