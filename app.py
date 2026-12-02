
import io
import os
import requests
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import py3Dmol

from xml.sax.saxutils import escape

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem, Draw, Crippen

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="MolecuScope | Molecular Explorer",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. CUSTOM DARK THEME
# ==================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #111315;
    color: #F4F3EF;
}

/* Main content */
[data-testid="stMain"] {
    background-color: #111315;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #191C1F;
    border-right: 1px solid #34383D;
}

/* Headers */
h1, h2, h3, h4 {
    color: #F4F3EF !important;
    font-weight: 650 !important;
}

/* General text */
.stMarkdown p,
.stMarkdown li,
.stCaption {
    color: #D5D7DA;
}

/* Accent text */
strong, b {
    color: #F28C28;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background-color: #F28C28 !important;
    color: #111315 !important;
    border: 1px solid #F28C28 !important;
    border-radius: 9px !important;
    font-weight: 700 !important;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #FFAA50 !important;
    border-color: #FFAA50 !important;
    transform: translateY(-2px);
}

/* Input fields */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
    background-color: #25292D !important;
    color: #FFFFFF !important;
    border: 1px solid #454A50 !important;
    border-radius: 8px !important;
}

/* Dropdowns */
.stSelectbox div[data-baseweb="select"] > div {
    background-color: #25292D !important;
    color: #FFFFFF !important;
    border-color: #454A50 !important;
}

/* Radio buttons */
.stRadio label {
    color: #F4F3EF !important;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #393E43;
    border-radius: 10px;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #1D2023;
    border: 1px dashed #F28C28;
    border-radius: 12px;
    padding: 12px;
}

/* Metrics */
[data-testid="stMetric"] {
    background-color: #202428;
    border: 1px solid #393E43;
    border-radius: 12px;
    padding: 16px;
}

[data-testid="stMetricValue"] {
    color: #F28C28 !important;
}

/* Dividers */
hr {
    border-color: #393E43 !important;
}

/* Captions */
[data-testid="stCaptionContainer"] {
    color: #AEB4BA !important;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #111315;
}

::-webkit-scrollbar-thumb {
    background: #555B61;
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: #F28C28;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. CONFIGURATION
# ==================================================

PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

CSV_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "molecule.csv"
)


# ==================================================
# 4. STARTER MOLECULE LIBRARY
# ==================================================

STARTER = [
    {"name": "Ethanol", "smiles": "CCO", "category": "Alcohol"},
    {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "category": "Drug / analgesic"},
    {"name": "Benzene", "smiles": "c1ccccc1", "category": "Aromatic hydrocarbon"},
    {"name": "Acetic acid", "smiles": "CC(=O)O", "category": "Carboxylic acid"},
    {"name": "Phenol", "smiles": "Oc1ccccc1", "category": "Phenol"},
    {"name": "Caffeine", "smiles": "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "category": "Alkaloid"},
    {"name": "Glucose", "smiles": "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O", "category": "Carbohydrate"},
    {"name": "Paracetamol", "smiles": "CC(=O)NC1=CC=C(C=C1)O", "category": "Drug / analgesic"},
    {"name": "Ibuprofen", "smiles": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O", "category": "Drug / NSAID"},
    {"name": "Nicotine", "smiles": "CN1CCC[C@H]1c2cccnc2", "category": "Alkaloid"},
    {"name": "Lactic acid", "smiles": "C[C@@H](O)C(=O)O", "category": "Organic acid"},
    {"name": "Urea", "smiles": "NC(=O)N", "category": "Organic compound"},
    {"name": "Glycine", "smiles": "NCC(=O)O", "category": "Amino acid"},
    {"name": "Acetone", "smiles": "CC(=O)C", "category": "Ketone"},
    {"name": "Citric acid", "smiles": "O=C(O)CC(O)(CC(=O)O)C(=O)O", "category": "Organic acid"},
    {"name": "Dopamine", "smiles": "NCCc1ccc(O)c(O)c1", "category": "Biogenic amine"},
]


# ==================================================
# 5. PUBCHEM SEARCH
# ==================================================

@st.cache_data(show_spinner=False, ttl=3600)
def pubchem_search(query):

    url = (
        f"{PUBCHEM}/compound/name/"
        f"{requests.utils.quote(query, safe='')}"
        "/property/Title,CanonicalSMILES,IsomericSMILES,"
        "MolecularFormula,MolecularWeight,InChIKey/JSON"
    )

    response = requests.get(url, timeout=20)

    if response.status_code == 404:
        return None

    response.raise_for_status()

    results = (
        response.json()
        .get("PropertyTable", {})
        .get("Properties", [])
    )

    return results[0] if results else None


# ==================================================
# 6. PUBCHEM 3D STRUCTURE
# ==================================================

@st.cache_data(show_spinner=False, ttl=3600)
def pubchem_3d_sdf(cid):

    url = (
        f"{PUBCHEM}/compound/cid/{cid}"
        "/SDF?record_type=3d"
    )

    response = requests.get(url, timeout=25)

    if response.status_code != 200:
        return None

    sdf = response.text

    if "V2000" in sdf or "V3000" in sdf:
        return sdf

    return None


# ==================================================
# 7. LOAD MOLECULE LIBRARY
# ==================================================

def load_library():

    if os.path.exists(CSV_FILE):

        try:

            df = pd.read_csv(CSV_FILE)

            df.columns = [
                str(c).strip().lower()
                for c in df.columns
            ]

            if "smiles" in df.columns:

                if "name" not in df.columns:
                    df["name"] = [
                        f"Molecule {i+1}"
                        for i in range(len(df))
                    ]

                if "category" not in df.columns:
                    df["category"] = "Uncategorized"

                return df[
                    ["name", "smiles", "category"]
                ].fillna("")

        except Exception as error:
            st.warning(f"CSV loading issue: {error}")

    return pd.DataFrame(STARTER)


# ==================================================
# 8. SMILES VALIDATION
# ==================================================

def get_molecule(smiles):

    if not isinstance(smiles, str) or not smiles.strip():
        return None

    try:
        return Chem.MolFromSmiles(smiles.strip())
    except Exception:
        return None


# ==================================================
# 9. MOLECULAR PROPERTIES
# ==================================================

def property_table(mol):

    data = [
        ("Molecular formula",
         rdMolDescriptors.CalcMolFormula(mol)),

        ("Molecular weight (g/mol)",
         round(Descriptors.MolWt(mol), 4)),

        ("Exact molecular weight (Da)",
         round(Descriptors.ExactMolWt(mol), 4)),

        ("XLogP",
         round(Crippen.MolLogP(mol), 3)),

        ("Topological polar surface area (Å²)",
         round(rdMolDescriptors.CalcTPSA(mol), 2)),

        ("Hydrogen-bond donors",
         rdMolDescriptors.CalcNumHBD(mol)),

        ("Hydrogen-bond acceptors",
         rdMolDescriptors.CalcNumHBA(mol)),

        ("Rotatable bonds",
         rdMolDescriptors.CalcNumRotatableBonds(mol)),

        ("Ring count",
         rdMolDescriptors.CalcNumRings(mol)),

        ("Heavy atoms",
         mol.GetNumHeavyAtoms()),

        ("Formal charge",
         Chem.GetFormalCharge(mol)),
    ]

    return pd.DataFrame(
        data,
        columns=["Property", "Value"]
    )


# ==================================================
# 10. 2D STRUCTURE
# ==================================================

def render_2d(mol):

    try:

        image = Draw.MolToImage(
            mol,
            size=(550, 400),
            kekulize=True
        )

        st.image(
            image,
            caption="2D Molecular Structure",
            use_container_width=True
        )

    except Exception as error:

        st.error(
            f"2D structure generation failed: {error}"
        )


# ==================================================
# 11. INTERACTIVE 3D STRUCTURE
# ==================================================

def render_3d(mol, sdf_text=None):

    view = py3Dmol.view(
        width=750,
        height=460
    )

    if sdf_text:

        view.addModel(
            sdf_text,
            "sdf"
        )

        source = "PubChem deposited 3D conformer"

    else:

        molecule_3d = Chem.AddHs(
            Chem.Mol(mol)
        )

        params = AllChem.ETKDGv3()
        params.randomSeed = 42

        status = AllChem.EmbedMolecule(
            molecule_3d,
            params
        )

        if status != 0:

            st.warning(
                "Could not generate a 3D conformer."
            )
            return

        try:

            result = AllChem.MMFFOptimizeMolecule(
                molecule_3d,
                maxIters=300
            )

            if result == -1:
                AllChem.UFFOptimizeMolecule(
                    molecule_3d,
                    maxIters=300
                )

        except Exception:

            try:
                AllChem.UFFOptimizeMolecule(
                    molecule_3d,
                    maxIters=300
                )
            except Exception:
                pass

        block = Chem.MolToMolBlock(
            molecule_3d
        )

        view.addModel(
            block,
            "mol"
        )

        source = "RDKit predicted 3D conformer"

    view.setStyle({
        "stick": {},
        "sphere": {"scale": 0.24}
    })

    view.setBackgroundColor("#F4F3EF")
    view.zoomTo()

    html = view._make_html()

    st.caption(source)

    components.html(
        html,
        height=480,
        scrolling=False
    )


# ==================================================
# 12. PDF REPORT
# ==================================================

def create_pdf(name, smiles, properties):

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=letter
    )

    styles = getSampleStyleSheet()

    story = []

    story.append(
        Paragraph(
            "MolecuScope - Molecular Analysis Report",
            styles["Title"]
        )
    )

    story.append(Spacer(1, 18))

    story.append(
        Paragraph(
            f"<b>Compound:</b> {escape(str(name))}",
            styles["BodyText"]
        )
    )

    story.append(
        Paragraph(
            f"<b>Canonical SMILES:</b> "
            f"{escape(str(smiles))}",
            styles["BodyText"]
        )
    )

    story.append(Spacer(1, 18))

    rows = [
        ["Property", "Value"]
    ] + properties.astype(str).values.tolist()

    table = Table(
        rows,
        colWidths=[270, 220]
    )

    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#202428")),

            ("TEXTCOLOR", (0, 0), (-1, 0),
             colors.white),

            ("GRID", (0, 0), (-1, -1),
             0.5, colors.grey),

            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#F1F1F1")]),

            ("PADDING", (0, 0), (-1, -1), 8),
        ])
    )

    story.append(table)

    story.append(Spacer(1, 18))

    story.append(
        Paragraph(
            "Calculated descriptors are computational estimates, "
            "not experimental measurements. Generated 3D structures "
            "are illustrative models.",
            styles["Italic"]
        )
    )

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# ==================================================
# 13. APPLICATION HEADER
# ==================================================

st.markdown(
    """
    <div style="
        padding: 12px 0 20px 0;
        border-bottom: 1px solid #393E43;
        margin-bottom: 25px;
    ">
        <div style="
            color: #F28C28;
            font-size: 13px;
            letter-spacing: 3px;
            font-weight: 700;
        ">
            MOLECULAR EXPLORATION PLATFORM
        </div>

        <h1 style="
            color: #F4F3EF;
            font-size: 42px;
            margin: 8px 0;
        ">
            🧬 MolecuScope
        </h1>

        <p style="
            color: #AEB4BA;
            font-size: 15px;
        ">
            Discover molecular structures, visualize 3D conformations
            and analyze physicochemical properties.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 14. SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:

    st.markdown(
        """
        <h2 style="color:#F28C28;">
            🧬 MolecuScope
        </h2>
        <p style="color:#AEB4BA;font-size:12px;">
            MOLECULAR ANALYSIS SUITE
        </p>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Explore")

    mode = st.radio(
        "Select molecule source",
        [
            "Molecule Library",
            "Search PubChem",
            "Upload CSV"
        ]
    )

    st.divider()

    st.markdown(
        """
        <p style="font-size:12px;color:#AEB4BA;">
            POWERED BY
        </p>
        <p style="color:#F28C28;font-weight:bold;">
            RDKit · PubChem · py3Dmol
        </p>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# 15. INITIALIZE MOLECULE DATA
# ==================================================

name = None
smiles = None
category = ""
source_sdf = None
cid = None


# ==================================================
# 16. MOLECULE LIBRARY
# ==================================================

if mode == "Molecule Library":

    df = load_library()

    search = st.text_input(
        "🔎 Search molecule library",
        placeholder="Enter name, SMILES or category"
    )

    if search:

        mask = df.astype(str).apply(
            lambda col: col.str.contains(
                search,
                case=False,
                na=False
            )
        ).any(axis=1)

        df = df[mask]

    st.subheader(
        f"Available molecules · {len(df)}"
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    if df.empty:

        st.info("No molecules found.")
        st.stop()

    selected = st.selectbox(
        "Select a molecule to analyze",
        df["name"].astype(str).tolist()
    )

    record = df[
        df["name"].astype(str) == selected
    ].iloc[0]

    name = str(record["name"])
    smiles = str(record["smiles"])
    category = str(record["category"])


# ==================================================
# 17. PUBCHEM SEARCH
# ==================================================

elif mode == "Search PubChem":

    query = st.text_input(
        "Search PubChem",
        placeholder="Example: Aspirin, Caffeine, Glucose"
    )

    if not query:

        st.info(
            "Enter a compound name to retrieve its information."
        )

        st.stop()

    try:

        with st.spinner("Connecting to PubChem..."):

            result = pubchem_search(query.strip())

    except requests.RequestException as error:

        st.error(
            f"PubChem connection failed: {error}"
        )

        st.stop()

    except (ValueError, KeyError):

        st.error(
            "Could not process the PubChem response."
        )

        st.stop()

    if not result:

        st.error(
            "No matching compound found. Try another name."
        )

        st.stop()

    name = result.get("Title") or query

    smiles = (
        result.get("ConnectivitySMILES")
        or result.get("CanonicalSMILES")
        or result.get("SMILES")
    )

    cid = result.get("CID")

    category = "Retrieved from PubChem"

    if not smiles:

        st.error(
            "PubChem did not return a usable SMILES string."
        )

        st.stop()

    st.success(
        f"Successfully retrieved: {name}"
    )

    if cid:

        st.caption(
            f"PubChem Compound ID: {cid}"
        )

        with st.spinner(
            "Checking PubChem 3D structure..."
        ):

            source_sdf = pubchem_3d_sdf(int(cid))


# ==================================================
# 18. CSV UPLOAD
# ==================================================

else:

    uploaded_file = st.file_uploader(
        "Upload your molecule CSV",
        type=["csv"]
    )

    st.caption(
        "Required column: smiles | Optional: name, category"
    )

    if uploaded_file is None:

        st.info("Upload a CSV file to continue.")

        st.stop()

    try:

        uploaded_df = pd.read_csv(
            uploaded_file
        )

    except Exception as error:

        st.error(
            f"CSV reading failed: {error}"
        )

        st.stop()

    uploaded_df.columns = [
        str(col).strip().lower()
        for col in uploaded_df.columns
    ]

    if "smiles" not in uploaded_df.columns:

        st.error(
            "Your CSV must contain a smiles column."
        )

        st.stop()

    if "name" not in uploaded_df.columns:

        uploaded_df["name"] = [
            f"Molecule {i+1}"
            for i in range(len(uploaded_df))
        ]

    if "category" not in uploaded_df.columns:

        uploaded_df["category"] = "Uncategorized"

    uploaded_df = uploaded_df[
        ["name", "smiles", "category"]
    ].fillna("")

    uploaded_df = uploaded_df[
        uploaded_df["smiles"].astype(str).str.strip().ne("")
    ]

    if uploaded_df.empty:

        st.warning(
            "No non-empty SMILES records found."
        )

        st.stop()

    st.subheader("Uploaded molecule records")

    st.dataframe(
        uploaded_df,
        use_container_width=True,
        hide_index=True
    )

    selected = st.selectbox(
        "Select molecule",
        uploaded_df["name"].astype(str).tolist()
    )

    record = uploaded_df[
        uploaded_df["name"].astype(str) == selected
    ].iloc[0]

    name = str(record["name"])
    smiles = str(record["smiles"])
    category = str(record["category"])


# ==================================================
# 19. VALIDATE SELECTED MOLECULE
# ==================================================

mol = get_molecule(smiles)

if mol is None:

    st.error(
        "Invalid or unsupported SMILES string."
    )

    st.code(smiles or "")

    st.stop()

canonical_smiles = Chem.MolToSmiles(
    mol,
    canonical=True
)


# ==================================================
# 20. MOLECULE INFORMATION
# ==================================================

st.divider()

st.markdown(
    f"""
    <div style="
        background:#1D2023;
        padding:18px;
        border-radius:12px;
        border-left:4px solid #F28C28;
        margin-bottom:20px;
    ">
        <div style="
            font-size:12px;
            color:#F28C28;
            letter-spacing:2px;
        ">
            CURRENTLY SELECTED COMPOUND
        </div>

        <div style="
            color:#F4F3EF;
            font-size:28px;
            font-weight:700;
            margin-top:5px;
        ">
            {escape(name)}
        </div>

        <div style="
            color:#AEB4BA;
            font-size:13px;
        ">
            {escape(category)}
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 21. STRUCTURE DISPLAY
# ==================================================

left, right = st.columns(
    [1, 1.15],
    gap="large"
)


with left:

    st.subheader("01 · 2D Structure")

    render_2d(mol)

    st.subheader("Canonical SMILES")

    st.code(
        canonical_smiles,
        language="text"
    )

    st.download_button(
        "⬇ Download SMILES",
        data=canonical_smiles,
        file_name="molecule.smi",
        mime="text/plain",
        use_container_width=True
    )


with right:

    st.subheader("02 · Interactive 3D Structure")

    try:

        render_3d(
            mol,
            source_sdf
        )

    except Exception as error:

        st.error(
            f"3D visualization failed: {error}"
        )


# ==================================================
# 22. MOLECULAR PROPERTIES
# ==================================================

st.divider()

st.subheader("03 · Physicochemical Properties")

properties = property_table(mol)

# Highlight key properties

formula = rdMolDescriptors.CalcMolFormula(mol)
weight = Descriptors.MolWt(mol)
logp = Crippen.MolLogP(mol)
tpsa = rdMolDescriptors.CalcTPSA(mol)

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Molecular Formula",
    formula
)

m2.metric(
    "Molecular Weight",
    f"{weight:.2f} g/mol"
)

m3.metric(
    "XLogP",
    f"{logp:.2f}"
)

m4.metric(
    "TPSA",
    f"{tpsa:.2f} Å²"
)

st.markdown("#### Complete descriptor table")

st.dataframe(
    properties,
    use_container_width=True,
    hide_index=True
)


# ==================================================
# 23. DOWNLOAD REPORTS
# ==================================================

st.divider()

st.subheader("04 · Export Analysis")

col1, col2 = st.columns(2)

with col1:

    st.download_button(
        "⬇ Download Properties CSV",
        data=properties.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="molecular_properties.csv",
        mime="text/csv",
        use_container_width=True
    )

with col2:

    pdf = create_pdf(
        name,
        canonical_smiles,
        properties
    )

    st.download_button(
        "⬇ Download PDF Report",
        data=pdf,
        file_name="molecular_report.pdf",
        mime="application/pdf",
        use_container_width=True
    )


# ==================================================
# 24. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        padding:20px 0;
    ">
        <h3 style="color:#F28C28;">
            🧬 MolecuScope
        </h3>

        <p style="
            color:#AEB4BA;
            font-size:12px;
        ">
            Molecular Exploration & Analysis Platform
        </p>

        <p style="
            color:#777F87;
            font-size:11px;
        ">
            Powered by RDKit · PubChem PUG REST · py3Dmol
        </p>

        <p style="
            color:#777F87;
            font-size:10px;
        ">
            Molecular descriptors are calculated estimates,
            not experimental measurements.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
