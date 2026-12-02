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

st.markdown("""
<div style="
    color:#F28C28;
    letter-spacing:3px;
    font-size:11px;
    font-weight:800;
    text-transform:uppercase;">
    Molecular Exploration Platform
</div>

<h1 style="
    color:#F4F3EF;
    font-size:42px;
    margin:8px 0 4px 0;">
    🧬 MolecuScope
</h1>

<p style="
    color:#AEB4BA;
    font-size:15px;
    margin-top:0;">
    Discover molecular structures, visualize 3D conformations
    and analyze physicochemical properties.
</p>
""", unsafe_allow_html=True)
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
    border-right: 1px solid #34383D;
}

h1, h2, h3, h4 {
    color: #F4F3EF !important;
    font-weight: 700 !important;
}

p, label, li {
    color: #E8E8E8;
}

[data-testid="stCaptionContainer"] {
    color: #AEB4BA !important;
}

.stButton > button,
.stDownloadButton > button {
    background: #F28C28;
    color: #111315 !important;
    border: 1px solid #F28C28;
    border-radius: 9px;
    font-weight: 700;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #FFAA50;
    border-color: #FFAA50;
    color: #111315 !important;
}

.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background: #25292D !important;
    color: #FFFFFF !important;
    border: 1px solid #454A50 !important;
    border-radius: 8px !important;
}

[data-baseweb="select"] > div {
    background: #25292D;
    border-color: #454A50;
    color: #FFFFFF;
}

[data-testid="stFileUploader"] {
    background: #1D2023;
    border: 1px dashed #F28C28;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #393E43;
    border-radius: 10px;
}

hr {
    border-color: #393E43 !important;
}

.molecule-card {
    background: #1D2023;
    border: 1px solid #34383D;
    border-radius: 14px;
    padding: 18px;
    margin: 8px 0 16px 0;
}

.metric-label {
    color: #AEB4BA;
    font-size: 12px;
}

.metric-value {
    color: #F4F3EF;
    font-size: 22px;
    font-weight: 700;
}
</style>
""" , unsafe_allow_html=True)


# ============================================================
# CONSTANTS AND DEFAULT MOLECULES
# ============================================================

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

DEFAULT_MOLECULES = [
    {"Name": "Ethanol", "SMILES": "CCO"},
    {"Name": "Aspirin", "SMILES": "CC(=O)OC1=CC=CC=C1C(=O)O"},
    {"Name": "Benzene", "SMILES": "C1=CC=CC=C1"},
    {"Name": "Acetic acid", "SMILES": "CC(=O)O"},
    {"Name": "Phenol", "SMILES": "C1=CC=C(C=C1)O"},
    {"Name": "Caffeine", "SMILES": "Cn1c(=O)c2c(ncn2C)n(C)c1=O"},
    {"Name": "Glucose", "SMILES": "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O"},
    {"Name": "Paracetamol", "SMILES": "CC(=O)NC1=CC=C(C=C1)O"},
    {"Name": "Ibuprofen", "SMILES": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"},
    {"Name": "Nicotine", "SMILES": "CN1CCC[C@H]1C2=CN=CC=C2"},
    {"Name": "Lactic acid", "SMILES": "C[C@@H](O)C(=O)O"},
    {"Name": "Urea", "SMILES": "NC(=O)N"},
    {"Name": "Glycine", "SMILES": "NCC(=O)O"},
    {"Name": "Acetone", "SMILES": "CC(=O)C"},
    {"Name": "Citric acid", "SMILES": "C(C(=O)O)C(CC(=O)O)(C(=O)O)O"},
    {"Name": "Dopamine", "SMILES": "NCCc1ccc(O)c(O)c1"},
]


# ============================================================
# MOLECULE HELPERS
# ============================================================

def molecule_from_smiles(smiles):

    if not isinstance(smiles, str) or not smiles.strip():
        return None

    try:
        mol = Chem.MolFromSmiles(smiles.strip())

        if mol is not None:
            Chem.SanitizeMol(mol)

        return mol

    except Exception:
        return None


def load_library():

    csv_path = next(
        (
            candidate
            for candidate in ["molecule.csv", "molecules.csv"]
            if os.path.exists(candidate)
        ),
        None
    )

    if csv_path:

        try:
            df = pd.read_csv(csv_path)

            df.columns = [
                str(c).strip().lower()
                for c in df.columns
            ]

            name_col = next(
                (c for c in ["name", "molecule", "compound", "title"]
                 if c in df.columns),
                None
            )

            smiles_col = next(
                (c for c in ["smiles", "canonicalsmiles", "canonical_smiles"]
                 if c in df.columns),
                None
            )

            if name_col and smiles_col:

                out = df[[name_col, smiles_col]].copy()
                out.columns = ["Name", "SMILES"]

                out = out.dropna(subset=["Name", "SMILES"])

                out["Name"] = out["Name"].astype(str)
                out["SMILES"] = out["SMILES"].astype(str)

                if not out.empty:
                    return out.reset_index(drop=True)

            st.warning(
                f"{csv_path} must contain a name column and a SMILES column."
            )

        except Exception as exc:
            st.warning(f"Could not read {csv_path}: {exc}")

    return pd.DataFrame(DEFAULT_MOLECULES)


# ============================================================
# PUBCHEM SEARCH
# ============================================================

@st.cache_data(show_spinner=False, ttl=3600)
def pubchem_search(query):

    url = (
        f"{PUBCHEM_BASE}/compound/name/"
        f"{requests.utils.quote(query, safe='')}"
        "/property/CanonicalSMILES,IsomericSMILES,"
        "MolecularFormula,MolecularWeight,InChIKey/JSON"
    )

    response = requests.get(url, timeout=20)
    response.raise_for_status()

    payload = response.json()

    props = payload.get("PropertyTable", {}).get("Properties", [])

    if not props:
        raise ValueError("No matching compound was returned by PubChem.")

    return props[0]


# ============================================================
# MOLECULAR PROPERTIES
# ============================================================

def get_properties(mol):

    return {
        "Molecular formula":
            rdMolDescriptors.CalcMolFormula(mol),

        "Molecular weight (g/mol)":
            round(Descriptors.MolWt(mol), 3),

        "Exact molecular weight (g/mol)":
            round(Descriptors.ExactMolWt(mol), 4),

        "XLogP":
            round(Crippen.MolLogP(mol), 3),

        "TPSA (Å²)":
            round(rdMolDescriptors.CalcTPSA(mol), 2),

        "Hydrogen bond donors":
            rdMolDescriptors.CalcNumHBD(mol),

        "Hydrogen bond acceptors":
            rdMolDescriptors.CalcNumHBA(mol),

        "Rotatable bonds":
            rdMolDescriptors.CalcNumRotatableBonds(mol),

        "Ring count":
            rdMolDescriptors.CalcNumRings(mol),

        "Heavy atoms":
            mol.GetNumHeavyAtoms(),

        "Formal charge":
            Chem.GetFormalCharge(mol)
    }


# ============================================================
# 2D STRUCTURE
# ============================================================

def draw_2d(mol):

    copy = Chem.Mol(mol)

    rdDepictor.Compute2DCoords(copy)

    return Draw.MolToImage(
        copy,
        size=(650, 450),
        kekulize=True
    )


# ============================================================
# INTERACTIVE 3D STRUCTURE
# ============================================================

def make_3d_html(mol, height=500):

    mol3d = Chem.AddHs(Chem.Mol(mol))

    params = AllChem.ETKDGv3()
    params.randomSeed = 0xF00D

    status = AllChem.EmbedMolecule(mol3d, params)

    if status != 0:
        raise ValueError(
            "RDKit could not generate a 3D conformer."
        )

    if AllChem.MMFFHasAllMoleculeParams(mol3d):

        AllChem.MMFFOptimizeMolecule(
            mol3d,
            maxIters=250
        )

    else:

        AllChem.UFFOptimizeMolecule(
            mol3d,
            maxIters=250
        )

    block = Chem.MolToMolBlock(mol3d)

    view = py3Dmol.view(
        width=900,
        height=height
    )

    view.addModel(block, "mol")

    view.setStyle({
        "stick": {"radius": 0.16},
        "sphere": {"scale": 0.22}
    })

    view.setBackgroundColor("#ffffff")
    view.zoomTo()

    return view._make_html()


# ============================================================
# PDF REPORT GENERATOR
# ============================================================

def make_pdf(name, smiles, properties, mol):

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "MolecuScopeTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#20252A"),
        fontSize=20,
        spaceAfter=8
    )

    small_style = ParagraphStyle(
        "SmallNote",
        parent=styles["BodyText"],
        textColor=colors.HexColor("#555555"),
        fontSize=8,
        leading=11
    )

    story = [

        Paragraph(
            "MolecuScope Molecular Report",
            title_style
        ),

        Paragraph(
            f"<b>Molecule:</b> {html.escape(str(name))}",
            styles["BodyText"]
        ),

        Paragraph(
            f"<b>SMILES:</b> {html.escape(str(smiles))}",
            small_style
        ),

        Spacer(1, 8 * mm)
    ]

    # Molecular structure image

    image_buffer = io.BytesIO()

    Draw.MolToImage(
        mol,
        size=(500, 350)
    ).save(image_buffer, format="PNG")

    image_buffer.seek(0)

    story.append(
        PDFImage(
            image_buffer,
            width=125 * mm,
            height=87.5 * mm
        )
    )

    story.append(Spacer(1, 5 * mm))

    # Properties table

    table_data = [["Property", "Value"]]

    table_data += [
        [k, str(v)]
        for k, v in properties.items()
    ]

    table = Table(
        table_data,
        colWidths=[85 * mm, 75 * mm]
    )

    table.setStyle(TableStyle([

        (
            "BACKGROUND",
            (0, 0),
            (-1, 0),
            colors.HexColor("#25292D")
        ),

        (
            "TEXTCOLOR",
            (0, 0),
            (-1, 0),
            colors.white
        ),

        (
            "FONTNAME",
            (0, 0),
            (-1, 0),
            "Helvetica-Bold"
        ),

        (
            "GRID",
            (0, 0),
            (-1, -1),
            0.4,
            colors.HexColor("#C8CDD2")
        ),

        (
            "ROWBACKGROUNDS",
            (0, 1),
            (-1, -1),
            [colors.white, colors.HexColor("#F3F5F6")]
        ),

        (
            "FONTSIZE",
            (0, 0),
            (-1, -1),
            9
        ),

        (
            "PADDING",
            (0, 0),
            (-1, -1),
            6
        )

    ]))

    story.extend([

        table,

        Spacer(1, 7 * mm),

        Paragraph(
            "Disclaimer: Molecular descriptors are calculated "
            "estimates and are not experimental measurements.",
            small_style
        )

    ])

    doc.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# ============================================================
# MOLECULE DISPLAY
# ============================================================

def show_molecule(name, smiles, source=""):

    mol = molecule_from_smiles(smiles)

    if mol is None:

        st.error(
            "This SMILES string could not be parsed by RDKit. "
            "Please check the input."
        )

        return

    props = get_properties(mol)

    st.markdown(f"## {name}")

    if source:
        st.caption(source)

    left, right = st.columns(
        [1, 1.15],
        gap="large"
    )

    # LEFT COLUMN

    with left:

        st.markdown("### 2D structure")

        st.image(
            draw_2d(mol),
            use_container_width=True
        )

        st.markdown("### SMILES")

        st.code(
            smiles,
            language="text"
        )

    # RIGHT COLUMN

    with right:

        st.markdown("### Molecular properties")

        prop_df = pd.DataFrame(
            [
                {"Property": key, "Value": value}
                for key, value in props.items()
            ]
        )

        st.dataframe(
            prop_df,
            hide_index=True,
            use_container_width=True
        )

        st.markdown("### Interactive 3D structure")

        try:

            html_3d = make_3d_html(mol)

            components.html(
                html_3d,
                height=520,
                scrolling=False
            )

        except Exception as exc:

            st.warning(
                f"3D rendering is unavailable for this molecule: {exc}"
            )

    # DOWNLOAD FILES

    csv_bytes = pd.DataFrame([
        {
            "Name": name,
            "SMILES": smiles,
            **props
        }
    ]).to_csv(index=False).encode("utf-8")

    try:

        pdf_bytes = make_pdf(
            name,
            smiles,
            props,
            mol
        )

    except Exception as exc:

        st.error(f"Could not generate PDF: {exc}")
        return

    col_a, col_b = st.columns(2)

    safe_name = "".join(
        c if c.isalnum() else "_"
        for c in name.lower()
    )

    with col_a:

        st.download_button(
            "⬇ Download properties (CSV)",
            data=csv_bytes,
            file_name=f"{safe_name}_properties.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col_b:

        st.download_button(
            "⬇ Download molecular report (PDF)",
            data=pdf_bytes,
            file_name=f"{safe_name}_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div style="padding: 10px 0 22px 0;">

    <div style="
        color:#F28C28;
        letter-spacing:3px;
        font-size:11px;
        font-weight:800;
        text-transform:uppercase;">

        Molecular Exploration Platform

    </div>

    <h1 style="
        color:#F4F3EF;
        font-size:42px;
        margin:8px 0 4px 0;">

        🧬 MolecuScope

    </h1>

    <p style="
        color:#AEB4BA;
        font-size:15px;
        margin-top:0;">

        Discover molecular structures, visualize 3D conformations
        and analyze physicochemical properties.

    </p>

</div>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown("## 🧬 MolecuScope")

st.sidebar.caption(
    "Molecular exploration workspace"
)

mode = st.sidebar.radio(
    "Choose a workspace",
    [
        "Molecule Library",
        "Search PubChem",
        "Upload CSV"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Powered by RDKit · PubChem PUG REST · py3Dmol"
)

st.sidebar.caption(
    "Calculated descriptors are estimates, "
    "not experimental measurements."
)


# ============================================================
# MAIN WORKSPACES
# ============================================================

if mode == "Molecule Library":

    library = load_library()

    st.subheader("Molecule Library")

    st.caption(
        f"Explore {len(library)} molecules from your molecule library."
    )

    names = library["Name"].astype(str).tolist()

    selected_name = st.selectbox(
        "Select a molecule",
        names
    )

    selected_row = library[
        library["Name"].astype(str) == selected_name
    ].iloc[0]

    show_molecule(
        selected_name,
        str(selected_row["SMILES"]),
        "Selected from your molecule library"
    )


elif mode == "Search PubChem":

    st.subheader("Search PubChem")

    query = st.text_input(
        "Enter a molecule name",
        placeholder="e.g. caffeine, aspirin, glucose"
    )

    if st.button("Search molecule", type="primary"):

        if not query.strip():

            st.warning("Enter a molecule name to search.")

        else:

            with st.spinner("Searching PubChem..."):

                try:

                    result = pubchem_search(query.strip())

                    smiles = (
                        result.get("IsomericSMILES")
                        or result.get("CanonicalSMILES")
                    )

                    name = query.strip()

                    if not smiles:

                        raise ValueError(
                            "PubChem did not return a usable SMILES string."
                        )

                    st.session_state["pubchem_result"] = {
                        "name": name,
                        "smiles": smiles,
                        "cid": result.get("CID")
                    }

                except requests.RequestException as exc:

                    st.error(
                        f"PubChem request failed: {exc}"
                    )

                except Exception as exc:

                    st.error(
                        f"Search failed: {exc}"
                    )

    result = st.session_state.get("pubchem_result")

    if result:

        show_molecule(
            result["name"],
            result["smiles"],
            f"PubChem result · CID {result.get('cid', 'not supplied')}"
        )


elif mode == "Upload CSV":

    st.subheader("Upload a molecule CSV")

    st.write(
        "Upload a CSV containing a molecule name column "
        "and a SMILES column."
    )

    uploaded = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            df = pd.read_csv(uploaded)

            df.columns = [
                str(c).strip().lower()
                for c in df.columns
            ]

            name_col = next(
                (
                    c for c in [
                        "name",
                        "molecule",
                        "compound",
                        "title"
                    ]
                    if c in df.columns
                ),
                None
            )

            smiles_col = next(
                (
                    c for c in [
                        "smiles",
                        "canonicalsmiles",
                        "canonical_smiles"
                    ]
                    if c in df.columns
                ),
                None
            )

            if not name_col or not smiles_col:

                st.error(
                    "CSV must include a name column "
                    "and a SMILES column."
                )

            else:

                clean = df[
                    [name_col, smiles_col]
                ].dropna().copy()

                clean.columns = ["Name", "SMILES"]

                clean["Name"] = clean["Name"].astype(str)

                clean["SMILES"] = clean["SMILES"].astype(str)

                if clean.empty:

                    st.warning(
                        "No valid molecule rows were found in the CSV."
                    )

                else:

                    st.success(
                        f"Loaded {len(clean)} molecule entries."
                    )

                    choice = st.selectbox(
                        "Choose an uploaded molecule",
                        clean["Name"].tolist()
                    )

                    row = clean[
                        clean["Name"] == choice
                    ].iloc[0]

                    show_molecule(
                        choice,
                        row["SMILES"],
                        "Loaded from uploaded CSV"
                    )

        except Exception as exc:

            st.error(
                f"Could not read this CSV: {exc}"
            )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown("""
<div style="
    text-align:center;
    padding:12px 0 18px 0;">

    <p style="
        color:#AEB4BA;
        font-size:12px;
        margin:4px 0;">

        Molecular Exploration & Analysis Platform

    </p>

    <p style="
        color:#777F87;
        font-size:11px;
        margin:4px 0;">

        Powered by RDKit · PubChem PUG REST · py3Dmol

    </p>

    <p style="
        color:#777F87;
        font-size:10px;
        margin:4px 0;">

        Molecular descriptors are calculated estimates,
        not experimental measurements.

    </p>

</div>
""", unsafe_allow_html=True)
