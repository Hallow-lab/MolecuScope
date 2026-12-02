```python
import io
import html
import os
import requests
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import py3Dmol

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem, Draw, Crippen
from rdkit.Chem import rdDepictor

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle, Image as PDFImage
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="MolecuScope | Molecular Exploration",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
.stApp {
    background: #111315;
    color: #F4F3EF;
}

[data-testid="stHeader"] {
    background: rgba(17,19,21,0.96);
}

section[data-testid="stMain"] {
    background: #111315;
}

section[data-testid="stSidebar"] {
    background: #191C1F;
