import io
import requests
import pandas as pd
import streamlit as st

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem, Draw
from rdkit.Chem import Crippen

import py3Dmol
from stmol import showmol
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet

st.set_page_config(page_title="Molecule Explorer", page_icon="🧬", layout="wide")

PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
DEFAULT_CSV = "molecule.csv"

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

@st.cache_data(show_spinner=False, ttl=3600)
def pubchem_search(query: str):
    url = (
        f"{PUBCHEM}/compound/name/{requests.utils.quote(query, safe='')}"
        "/property/Title,CanonicalSMILES,IsomericSMILES,MolecularFormula,"
        "MolecularWeight,InChIKey/JSON"
    )
    response = requests.get(url, timeout=20)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    props = response.json().get("PropertyTable", {}).get("Properties", [])
    return props[0] if props else None

@st.cache_data(show_spinner=False, ttl=3600)
def pubchem_3d_sdf(cid: int):
    url = f"{PUBCHEM}/compound/cid/{cid}/SDF?record_type=3d"
    response = requests.get(url, timeout=25)
    if response.status_code != 200:
        return None
    body = response.text
    return body if ("V2000" in body or "V3000" in body) else None

def load_library():
    path = os.path.join(os.path.dirname(__file__), DEFAULT_CSV)
    if os.path.exists(path):
        try:
            data = pd.read_csv(path)
            data.columns = [str(c).strip().lower() for c in data.columns]
            if "smiles" in data.columns:
                if "name" not in data.columns:
                    data["name"] = [f"Molecule {i+1}" for i in range(len(data))]
                if "category" not in data.columns:
                    data["category"] = "Uncategorized"
                return data[["name", "smiles", "category"]].fillna("")
        except Exception:
            pass
    return pd.DataFrame(STARTER)

def parse_smiles(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    return Chem.MolFromSmiles(smiles.strip())

def property_table(mol):
    return pd.DataFrame([
        ("Molecular formula", rdMolDescriptors.CalcMolFormula(mol)),
        ("Molecular weight (g/mol)", round(Descriptors.MolWt(mol), 4)),
        ("Exact molecular weight (Da)", round(Descriptors.ExactMolWt(mol), 4)),
        ("XLogP", round(Crippen.MolLogP(mol), 3)),
        ("Topological polar surface area (Å²)", round(rdMolDescriptors.CalcTPSA(mol), 2)),
        ("Hydrogen-bond donors", rdMolDescriptors.CalcNumHBD(mol)),
        ("Hydrogen-bond acceptors", rdMolDescriptors.CalcNumHBA(mol)),
        ("Rotatable bonds", rdMolDescriptors.CalcNumRotatableBonds(mol)),
        ("Ring count", rdMolDescriptors.CalcNumRings(mol)),
        ("Heavy atoms", mol.GetNumHeavyAtoms()),
        ("Formal charge", Chem.GetFormalCharge(mol)),
    ], columns=["Property", "Value"])

def make_pdf(name, smiles, properties):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Molecule Explorer – Molecular Report", styles["Title"]),
        Spacer(1, 12),
        Paragraph(f"<b>Compound:</b> {name}", styles["BodyText"]),
        Paragraph(f"<b>Canonical SMILES:</b> {smiles}", styles["BodyText"]),
        Spacer(1, 12),
    ]
    rows = [["Property", "Value"]] + properties.astype(str).values.tolist()
    table = Table(rows, colWidths=[260, 230])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#183153")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(table)
    story.append(Spacer(1, 12))
    story.append(Paragraph(
        "Descriptors are calculated predictions, not experimental measurements. "
        "3D conformations generated locally are illustrative computational models.",
        styles["Italic"],
    ))
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

def render_3d(mol, sdf_text=None):
    view = py3Dmol.view(width=720, height=460)
    if sdf_text:
        view.addModel(sdf_text, "sdf")
    else:
        m3d = Chem.AddHs(Chem.Mol(mol))
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        status = AllChem.EmbedMolecule(m3d, params)
        if status != 0:
            st.warning("RDKit could not generate a 3D conformer for this molecule.")
            return
        try:
            AllChem.MMFFOptimizeMolecule(m3d, maxIters=300)
        except Exception:
            try:
                AllChem.UFFOptimizeMolecule(m3d, maxIters=300)
            except Exception:
                pass
        view.addModel(Chem.MolToMolBlock(m3d), "mol")
    view.setStyle({"stick": {}, "sphere": {"scale": 0.24}})
    view.setBackgroundColor("#ffffff")
    view.zoomTo()
    showmol(view, height=470, width=720)

st.title("🧬 Molecule Explorer")
st.caption("Explore molecular structures, 3D conformations, SMILES and calculated physicochemical properties.")

with st.sidebar:
    st.header("Molecule source")
    mode = st.radio("Choose a source", ["Molecule library", "Search PubChem", "Upload molecule CSV"])
    st.caption("PubChem search requires an active internet connection.")

name, smiles, category, sdf_text = None, None, "", None
cid = None

if mode == "Molecule library":
    df = load_library()
    query = st.text_input("Filter molecules", placeholder="Name, SMILES or category")
    if query:
        mask = df.astype(str).apply(
            lambda col: col.str.contains(query, case=False, na=False)
        ).any(axis=1)
        df = df[mask]
    st.subheader(f"Molecule library · {len(df)} shown")
    st.dataframe(df, use_container_width=True, hide_index=True)
    if df.empty:
        st.info("No molecules match your filter.")
        st.stop()
    selected = st.selectbox("Select a molecule", df["name"].astype(str).tolist())
    record = df[df["name"].astype(str) == selected].iloc[0]
    name, smiles, category = str(record["name"]), str(record["smiles"]), str(record["category"])

elif mode == "Search PubChem":
    query = st.text_input("Compound name", placeholder="e.g. caffeine, aspirin, glucose")
    if not query:
        st.info("Enter a compound name to search PubChem.")
        st.stop()
    try:
        with st.spinner("Searching PubChem..."):
            result = pubchem_search(query.strip())
    except requests.RequestException as exc:
        st.error(f"PubChem request failed: {exc}")
        st.stop()
    except ValueError:
        st.error("PubChem returned an unreadable response.")
        st.stop()
    if not result:
        st.error("No matching PubChem compound was found. Try another name.")
        st.stop()
    name = result.get("Title") or query
    smiles = result.get("ConnectivitySMILES") or result.get("CanonicalSMILES") or result.get("SMILES")
    cid = result.get("CID")
    category = "Retrieved from PubChem"
    if not smiles:
        st.error("PubChem did not return a usable SMILES string.")
        st.stop()
    st.success(f"Loaded {name}" + (f" · PubChem CID {cid}" if cid else ""))
    if cid:
        with st.spinner("Checking for a deposited PubChem 3D conformer..."):
            sdf_text = pubchem_3d_sdf(int(cid))

else:
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    st.caption("Required column: smiles. Optional columns: name and category.")
    if uploaded is None:
        st.stop()
    try:
        up = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        st.stop()
    up.columns = [str(c).strip().lower() for c in up.columns]
    if "smiles" not in up.columns:
        st.error("Your CSV must contain a 'smiles' column.")
        st.stop()
    if "name" not in up.columns:
        up["name"] = [f"Molecule {i+1}" for i in range(len(up))]
    if "category" not in up.columns:
        up["category"] = "Uncategorized"
    up = up[["name", "smiles", "category"]].fillna("")
    up = up[up["smiles"].astype(str).str.strip().ne("")]
    if up.empty:
        st.warning("No non-empty SMILES records were found.")
        st.stop()
    st.dataframe(up, use_container_width=True, hide_index=True)
    selected = st.selectbox("Select a molecule", up["name"].astype(str).tolist())
    record = up[up["name"].astype(str) == selected].iloc[0]
    name, smiles, category = str(record["name"]), str(record["smiles"]), str(record["category"])

mol = parse_smiles(smiles)
if mol is None:
    st.error("This SMILES string is invalid or unsupported by RDKit.")
    st.code(smiles or "")
    st.stop()

canonical = Chem.MolToSmiles(mol, canonical=True)
st.divider()
st.header(name)
if category:
    st.caption(f"Category: {category}")

left, right = st.columns([1, 1.15], gap="large")
with left:
    st.subheader("2D molecular structure")
    try:
        image = Draw.MolToImage(mol, size=(560, 420), kekulize=True)
        st.image(image, use_container_width=True)
    except Exception as exc:
        st.warning(f"Could not draw the 2D structure: {exc}")
    st.subheader("Canonical SMILES")
    st.code(canonical, language="text")
    st.download_button(
        "Download SMILES",
        data=canonical,
        file_name=f"{name.lower().replace(' ', '_')}.smi",
        mime="text/plain",
    )

with right:
    st.subheader("Interactive 3D structure")
    if sdf_text:
        st.caption("Using a deposited PubChem 3D conformer.")
    else:
        st.caption("Generated locally with RDKit (predicted conformer).")
    render_3d(mol, sdf_text)

st.subheader("Molecular properties")
props = property_table(mol)
st.dataframe(props, use_container_width=True, hide_index=True)
st.download_button(
    "Download properties as CSV",
    data=props.to_csv(index=False).encode("utf-8"),
    file_name=f"{name.lower().replace(' ', '_')}_properties.csv",
    mime="text/csv",
)
st.download_button(
    "Download molecular report as PDF",
    data=make_pdf(name, canonical, props),
    file_name=f"{name.lower().replace(' ', '_')}_report.pdf",
    mime="application/pdf",
)
st.caption(
    "Calculated properties are cheminformatics descriptors, not experimental measurements. "
    "3D conformers are illustrative predictions unless a deposited PubChem conformer is available."
)
st.markdown(
    "**Data and tools:** PubChem PUG REST for compound retrieval; RDKit for SMILES parsing, "
    "2D depiction, 3D conformer generation and descriptors; py3Dmol/stmol for 3D display."
)
