
import io
import os
import requests
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import py3Dmol

from xml.sax.saxutils import escape

from rdkit import Chem
from rdkit.Chem import (
    Descriptors,
    rdMolDescriptors,
    AllChem,
    Draw,
    Crippen,
)

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.lib.styles import getSampleStyleSheet


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MolecuScope",
    page_icon="🧬",
    layout="wide",
)

PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
CSV_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "molecule.csv",
)


# --------------------------------------------------
# STARTER MOLECULE LIBRARY
# --------------------------------------------------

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


# --------------------------------------------------
# PUBCHEM SEARCH
# --------------------------------------------------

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

    properties = (
        response.json()
        .get("PropertyTable", {})
        .get("Properties", [])
    )

    return properties[0] if properties else None


# --------------------------------------------------
# PUBCHEM 3D CONFORMER
# --------------------------------------------------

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


# --------------------------------------------------
# LOAD MOLECULE CSV
# --------------------------------------------------

def load_library():

    if os.path.exists(CSV_FILE):

        try:
            df = pd.read_csv(CSV_FILE)

            df.columns = [
                str(column).strip().lower()
                for column in df.columns
            ]

            if "smiles" in df.columns:

                if "name" not in df.columns:
                    df["name"] = [
                        f"Molecule {i + 1}"
                        for i in range(len(df))
                    ]

                if "category" not in df.columns:
                    df["category"] = "Uncategorized"

                return df[
                    ["name", "smiles", "category"]
                ].fillna("")

        except Exception as error:
            st.warning(
                f"Could not read molecule.csv: {error}"
            )

    return pd.DataFrame(STARTER)


# --------------------------------------------------
# SMILES PARSING
# --------------------------------------------------

def get_molecule(smiles):

    if not isinstance(smiles, str):
        return None

    if not smiles.strip():
        return None

    try:
        return Chem.MolFromSmiles(smiles.strip())
    except Exception:
        return None


# --------------------------------------------------
# MOLECULAR PROPERTIES
# --------------------------------------------------

def property_table(mol):

    return pd.DataFrame(
        [
            (
                "Molecular formula",
                rdMolDescriptors.CalcMolFormula(mol),
            ),
            (
                "Molecular weight (g/mol)",
                round(Descriptors.MolWt(mol), 4),
            ),
            (
                "Exact molecular weight (Da)",
                round(Descriptors.ExactMolWt(mol), 4),
            ),
            (
                "XLogP",
                round(Crippen.MolLogP(mol), 3),
            ),
            (
                "Topological polar surface area (Å²)",
                round(rdMolDescriptors.CalcTPSA(mol), 2),
            ),
            (
                "Hydrogen-bond donors",
                rdMolDescriptors.CalcNumHBD(mol),
            ),
            (
                "Hydrogen-bond acceptors",
                rdMolDescriptors.CalcNumHBA(mol),
            ),
            (
                "Rotatable bonds",
                rdMolDescriptors.CalcNumRotatableBonds(mol),
            ),
            (
                "Ring count",
                rdMolDescriptors.CalcNumRings(mol),
            ),
            (
                "Heavy atoms",
                mol.GetNumHeavyAtoms(),
            ),
            (
                "Formal charge",
                Chem.GetFormalCharge(mol),
            ),
        ],
        columns=["Property", "Value"],
    )


# --------------------------------------------------
# 2D STRUCTURE GENERATION
# --------------------------------------------------

def render_2d(mol):

    try:

        image = Draw.MolToImage(
            mol,
            size=(550, 400),
            kekulize=True,
        )

        st.image(
            image,
            caption="2D Molecular Structure",
            use_container_width=True,
        )

    except Exception as error:

        st.error(
            f"2D structure generation failed: {error}"
        )


# --------------------------------------------------
# INTERACTIVE 3D STRUCTURE
# --------------------------------------------------

def render_3d(mol, sdf_text=None):

    view = py3Dmol.view(
        width=750,
        height=460,
    )

    if sdf_text:

        view.addModel(
            sdf_text,
            "sdf",
        )

        conformer_source = "PubChem deposited 3D conformer"

    else:

        molecule_3d = Chem.AddHs(
            Chem.Mol(mol)
        )

        params = AllChem.ETKDGv3()
        params.randomSeed = 42

        status = AllChem.EmbedMolecule(
            molecule_3d,
            params,
        )

        if status != 0:

            st.warning(
                "RDKit could not generate a 3D conformer."
            )
            return

        try:

            AllChem.MMFFOptimizeMolecule(
                molecule_3d,
                maxIters=300,
            )

        except Exception:

            try:
                AllChem.UFFOptimizeMolecule(
                    molecule_3d,
                    maxIters=300,
                )
            except Exception:
                pass

        mol_block = Chem.MolToMolBlock(
            molecule_3d
        )

        view.addModel(
            mol_block,
            "mol",
        )

        conformer_source = "RDKit generated 3D conformer"

    view.setStyle(
        {
            "stick": {},
            "sphere": {
                "scale": 0.24
            },
        }
    )

    view.setBackgroundColor("#ffffff")
    view.zoomTo()

    html = view._make_html()

    st.caption(conformer_source)

    components.html(
        html,
        height=480,
        width=760,
        scrolling=False,
    )


# --------------------------------------------------
# PDF REPORT GENERATION
# --------------------------------------------------

def create_pdf(name, smiles, properties):

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
    )

    styles = getSampleStyleSheet()

    story = []

    safe_name = escape(str(name))
    safe_smiles = escape(str(smiles))

    story.append(
        Paragraph(
            "MolecuScope - Molecular Analysis Report",
            styles["Title"],
        )
    )

    story.append(Spacer(1, 18))

    story.append(
        Paragraph(
            f"<b>Compound:</b> {safe_name}",
            styles["BodyText"],
        )
    )

    story.append(
        Paragraph(
            f"<b>Canonical SMILES:</b> {safe_smiles}",
            styles["BodyText"],
        )
    )

    story.append(Spacer(1, 18))

    table_data = [
        ["Property", "Value"]
    ] + properties.astype(str).values.tolist()

    table = Table(
        table_data,
        colWidths=[270, 220],
    )

    table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#183153"),
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white,
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.grey,
                ),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [
                        colors.white,
                        colors.HexColor("#F1F5F9"),
                    ],
                ),
                (
                    "PADDING",
                    (0, 0),
                    (-1, -1),
                    8,
                ),
            ]
        )
    )

    story.append(table)

    story.append(Spacer(1, 18))

    story.append(
        Paragraph(
            "Calculated descriptors are computational "
            "estimates and are not experimental measurements. "
            "Generated 3D conformations are illustrative models.",
            styles["Italic"],
        )
    )

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("🧬 MolecuScope")

st.markdown(
    """
    Explore chemical compounds using molecular structures,
    3D conformations, SMILES and physicochemical properties.

    **Powered by RDKit and PubChem.**
    """
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🔬 MolecuScope")

    st.subheader("Molecule Explorer")

    mode = st.radio(
        "Select molecule source",
        [
            "Molecule Library",
            "Search PubChem",
            "Upload CSV",
        ],
    )

    st.divider()

    st.caption(
        "PubChem searches require an internet connection."
    )


# --------------------------------------------------
# INITIALIZE SELECTION
# --------------------------------------------------

name = None
smiles = None
category = ""
source_sdf = None
cid = None


# --------------------------------------------------
# MODE 1: MOLECULE LIBRARY
# --------------------------------------------------

if mode == "Molecule Library":

    df = load_library()

    search = st.text_input(
        "Search molecule library",
        placeholder="Enter name, SMILES or category",
    )

    if search:

        mask = df.astype(str).apply(
            lambda column: column.str.contains(
                search,
                case=False,
                na=False,
            )
        ).any(axis=1)

        df = df[mask]

    st.subheader(
        f"Molecule Library ({len(df)} molecules)"
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
    )

    if df.empty:

        st.info(
            "No molecules found. Try another search."
        )

        st.stop()

    selected = st.selectbox(
        "Select a molecule",
        df["name"].astype(str).tolist(),
    )

    record = df[
        df["name"].astype(str) == selected
    ].iloc[0]

    name = str(record["name"])
    smiles = str(record["smiles"])
    category = str(record["category"])


# --------------------------------------------------
# MODE 2: PUBCHEM SEARCH
# --------------------------------------------------

elif mode == "Search PubChem":

    query = st.text_input(
        "Enter compound name",
        placeholder="Example: Aspirin, Caffeine, Glucose",
    )

    if not query:

        st.info(
            "Enter a compound name to search PubChem."
        )

        st.stop()

    try:

        with st.spinner("Searching PubChem..."):

            result = pubchem_search(query.strip())

    except requests.RequestException as error:

        st.error(
            f"PubChem connection failed: {error}"
        )

        st.stop()

    except (ValueError, KeyError):

        st.error(
            "Could not read the PubChem response."
        )

        st.stop()

    if not result:

        st.error(
            "No matching compound found in PubChem."
        )

        st.stop()

    name = result.get("Title") or query

    smiles = (
        result.get("ConnectivitySMILES")
        or result.get("CanonicalSMILES")
        or result.get("SMILES")
    )

    cid = result.get("CID")

    category = "PubChem compound"

    if not smiles:

        st.error(
            "PubChem did not return a usable SMILES string."
        )

        st.stop()

    st.success(
        f"Successfully loaded: {name}"
    )

    if cid:

        st.caption(
            f"PubChem CID: {cid}"
        )

        with st.spinner(
            "Checking PubChem 3D conformer availability..."
        ):

            source_sdf = pubchem_3d_sdf(int(cid))


# --------------------------------------------------
# MODE 3: UPLOAD CSV
# --------------------------------------------------

else:

    uploaded_file = st.file_uploader(
        "Upload your molecule CSV",
        type=["csv"],
    )

    st.caption(
        "Required column: smiles. "
        "Optional columns: name and category."
    )

    if uploaded_file is None:

        st.info(
            "Upload a CSV file to continue."
        )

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
        str(column).strip().lower()
        for column in uploaded_df.columns
    ]

    if "smiles" not in uploaded_df.columns:

        st.error(
            "CSV must contain a smiles column."
        )

        st.stop()

    if "name" not in uploaded_df.columns:

        uploaded_df["name"] = [
            f"Molecule {i + 1}"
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
            "No valid SMILES records were found."
        )

        st.stop()

    st.subheader("Uploaded Molecules")

    st.dataframe(
        uploaded_df,
        use_container_width=True,
        hide_index=True,
    )

    selected = st.selectbox(
        "Select a molecule",
        uploaded_df["name"].astype(str).tolist(),
    )

    record = uploaded_df[
        uploaded_df["name"].astype(str) == selected
    ].iloc[0]

    name = str(record["name"])
    smiles = str(record["smiles"])
    category = str(record["category"])


# --------------------------------------------------
# VALIDATE MOLECULE
# --------------------------------------------------

mol = get_molecule(smiles)

if mol is None:

    st.error(
        "Invalid or unsupported SMILES string."
    )

    st.code(smiles or "")

    st.stop()


canonical_smiles = Chem.MolToSmiles(
    mol,
    canonical=True,
)


# --------------------------------------------------
# MOLECULE DISPLAY
# --------------------------------------------------

st.divider()

st.header(f"🧪 {name}")

if category:

    st.caption(
        f"Category: {category}"
    )


left, right = st.columns(
    [1, 1.15],
    gap="large",
)


# --------------------------------------------------
# LEFT COLUMN: 2D AND SMILES
# --------------------------------------------------

with left:

    st.subheader("2D Molecular Structure")

    render_2d(mol)

    st.subheader("Canonical SMILES")

    st.code(
        canonical_smiles,
        language="text",
    )

    st.download_button(
        "Download SMILES",
        data=canonical_smiles,
        file_name="molecule.smi",
        mime="text/plain",
    )


# --------------------------------------------------
# RIGHT COLUMN: 3D VIEW
# --------------------------------------------------

with right:

    st.subheader("Interactive 3D Structure")

    try:

        render_3d(
            mol,
            source_sdf,
        )

    except Exception as error:

        st.error(
            f"3D visualization failed: {error}"
        )

        st.info(
            "Try another molecule or use its RDKit-generated conformer."
        )


# --------------------------------------------------
# MOLECULAR PROPERTIES
# --------------------------------------------------

st.divider()

st.subheader("📊 Molecular Properties")

properties = property_table(mol)

st.dataframe(
    properties,
    use_container_width=True,
    hide_index=True,
)


# --------------------------------------------------
# DOWNLOAD REPORTS
# --------------------------------------------------

st.divider()

st.subheader("📥 Export Molecular Analysis")

col1, col2 = st.columns(2)

with col1:

    st.download_button(
        "Download Properties CSV",
        data=properties.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="molecular_properties.csv",
        mime="text/csv",
        use_container_width=True,
    )

with col2:

    pdf_data = create_pdf(
        name,
        canonical_smiles,
        properties,
    )

    st.download_button(
        "Download PDF Report",
        data=pdf_data,
        file_name="molecular_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    """
    MolecuScope | Molecular Exploration Platform

    Data source: PubChem PUG REST API.

    Computational tools: RDKit, py3Dmol, Streamlit and ReportLab.

    Molecular descriptors are calculated estimates, not experimental measurements.
    """
)
