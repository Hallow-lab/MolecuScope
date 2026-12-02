"""ChemVerse - a Streamlit molecule explorer.

Needs only: streamlit, rdkit, pandas, requests, reportlab (see requirements.txt).
The 3D viewer uses 3Dmol.js loaded from a CDN, so no extra Python package is required.
Add molecules by editing molecule.csv (columns: name,smiles,category).
"""
import base64
import io
import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, Draw, Lipinski, rdMolDescriptors, rdMolTransforms
from rdkit.Chem.Draw import rdMolDraw2D

st.set_page_config(page_title="ChemVerse", page_icon="🧬", layout="wide")

CSV_PATH = Path(__file__).with_name("molecule.csv")

FALLBACK = [
    ("Ethanol", "CCO", "Alcohol"),
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O", "Drug / analgesic"),
    ("Benzene", "c1ccccc1", "Aromatic hydrocarbon"),
    ("Caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "Alkaloid"),
]

PROP_MEANING = {
    "Molecular formula": "Count of each element in the molecule.",
    "Molecular weight (g/mol)": "Average mass of one mole of the compound.",
    "Exact mass (Da)": "Mass using the most abundant isotope of each element (used in mass spectrometry).",
    "LogP (Crippen)": "Estimated lipophilicity. Higher = more fat-soluble, lower = more water-soluble.",
    "TPSA (A^2)": "Topological polar surface area; relates to membrane permeability.",
    "H-bond donors": "N-H and O-H groups that can donate a hydrogen bond.",
    "H-bond acceptors": "N and O atoms that can accept a hydrogen bond.",
    "Rotatable bonds": "Single bonds that can rotate freely; a measure of flexibility.",
    "Rings": "Total number of rings.",
    "Aromatic rings": "Number of aromatic rings.",
    "Heavy atoms": "Number of non-hydrogen atoms.",
    "Stereocentres": "Atoms with defined or possible stereochemistry.",
    "Fraction sp3 carbons": "Share of carbons that are sp3 (saturated). Higher = more 3D character.",
    "Molar refractivity": "Related to molecular volume and polarisability.",
    "Formal charge": "Net charge of the molecule.",
}

# Typical bond lengths in Angstrom (approximate textbook values)
TYPICAL_BOND = {
    ("C", "C", "SINGLE"): "1.54", ("C", "C", "DOUBLE"): "1.34", ("C", "C", "TRIPLE"): "1.20",
    ("C", "C", "AROMATIC"): "1.40", ("C", "H", "SINGLE"): "1.09", ("C", "O", "SINGLE"): "1.43",
    ("C", "O", "DOUBLE"): "1.21", ("C", "N", "SINGLE"): "1.47", ("C", "N", "DOUBLE"): "1.28",
    ("C", "N", "AROMATIC"): "1.34", ("C", "O", "AROMATIC"): "1.36", ("H", "O", "SINGLE"): "0.96",
    ("H", "N", "SINGLE"): "1.01", ("C", "S", "SINGLE"): "1.82", ("C", "F", "SINGLE"): "1.35",
    ("C", "Cl", "SINGLE"): "1.77", ("N", "N", "SINGLE"): "1.45", ("N", "O", "SINGLE"): "1.40",
}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_catalog():
    try:
        df = pd.read_csv(CSV_PATH)
        df.columns = [c.strip().lower() for c in df.columns]
        if "category" not in df.columns:
            df["category"] = "Uncategorised"
        df = df[["name", "smiles", "category"]].dropna(subset=["name", "smiles"])
    except Exception:
        df = pd.DataFrame(FALLBACK, columns=["name", "smiles", "category"])
    df["name"] = df["name"].astype(str).str.strip()
    df["smiles"] = df["smiles"].astype(str).str.strip()
    df["category"] = df["category"].fillna("Uncategorised").astype(str).str.strip()
    return df.drop_duplicates("name").reset_index(drop=True)


CATALOG = load_catalog()


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "molecule"


def get_entry(key):
    if key == "custom":
        smi = st.session_state.get("custom_smiles")
        if smi:
            return {"name": "Custom molecule", "smiles": smi, "category": "User supplied"}
        return None
    for row in CATALOG.itertuples():
        if slugify(row.name) == key:
            return {"name": row.name, "smiles": row.smiles, "category": row.category}
    return None


# ----------------------------------------------------------------------------
# Navigation callbacks
# ----------------------------------------------------------------------------

def go_home():
    st.query_params.clear()
    st.session_state["custom_error"] = False


def open_mol(slug):
    st.query_params["mol"] = slug


def open_custom():
    smi = (st.session_state.get("custom_input") or "").strip()
    if smi and Chem.MolFromSmiles(smi) is not None:
        st.session_state["custom_smiles"] = smi
        st.session_state["custom_error"] = False
        st.query_params["mol"] = "custom"
    else:
        st.session_state["custom_error"] = True


# ----------------------------------------------------------------------------
# Chemistry helpers
# ----------------------------------------------------------------------------

def mol_svg(mol, w=300, h=220, indices=False):
    drawer = rdMolDraw2D.MolDraw2DSVG(w, h)
    if indices:
        drawer.drawOptions().addAtomIndices = True
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def svg_html(svg, max_width=None):
    b64 = base64.b64encode(svg.encode("utf-8")).decode()
    style = f"max-width:{max_width}px;" if max_width else ""
    return (f'<div style="text-align:center"><img src="data:image/svg+xml;base64,{b64}" '
            f'style="width:100%;{style}background:#fff;border-radius:8px"/></div>')


def compute_props(mol):
    props = {
        "Molecular formula": rdMolDescriptors.CalcMolFormula(mol),
        "Molecular weight (g/mol)": round(Descriptors.MolWt(mol), 3),
        "Exact mass (Da)": round(Descriptors.ExactMolWt(mol), 4),
        "LogP (Crippen)": round(Crippen.MolLogP(mol), 2),
        "TPSA (A^2)": round(rdMolDescriptors.CalcTPSA(mol), 2),
        "H-bond donors": Lipinski.NumHDonors(mol),
        "H-bond acceptors": Lipinski.NumHAcceptors(mol),
        "Rotatable bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "Rings": rdMolDescriptors.CalcNumRings(mol),
        "Aromatic rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        "Heavy atoms": mol.GetNumHeavyAtoms(),
        "Stereocentres": len(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)),
        "Fraction sp3 carbons": round(rdMolDescriptors.CalcFractionCSP3(mol), 2),
        "Molar refractivity": round(Crippen.MolMR(mol), 2),
        "Formal charge": Chem.GetFormalCharge(mol),
    }
    violations = sum([
        props["Molecular weight (g/mol)"] > 500,
        props["LogP (Crippen)"] > 5,
        props["H-bond donors"] > 5,
        props["H-bond acceptors"] > 10,
    ])
    return props, violations


def compute_ids(mol, input_smiles):
    ids = {
        "Input SMILES": input_smiles,
        "Canonical SMILES": Chem.MolToSmiles(mol, isomericSmiles=False),
        "Isomeric SMILES": Chem.MolToSmiles(mol, isomericSmiles=True),
        "InChI": "Not available",
        "InChIKey": "Not available",
    }
    try:
        inchi = Chem.MolToInchi(mol)
        if inchi:
            ids["InChI"] = inchi
            ids["InChIKey"] = Chem.InchiToInchiKey(inchi)
    except Exception:
        pass
    return ids


@st.cache_data(show_spinner=False)
def build_3d(smiles):
    """Embed and optimise a 3D conformer. Returns file contents as strings, or None."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    m = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(m, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(m, params) != 0:
            return None
    try:
        if AllChem.MMFFHasAllMoleculeParams(m):
            AllChem.MMFFOptimizeMolecule(m, maxIters=500)
        else:
            AllChem.UFFOptimizeMolecule(m, maxIters=500)
    except Exception:
        pass
    sdf_buf = io.StringIO()
    writer = Chem.SDWriter(sdf_buf)
    writer.write(m)
    writer.close()
    return {
        "mol": Chem.MolToMolBlock(m),
        "sdf": sdf_buf.getvalue(),
        "pdb": Chem.MolToPDBBlock(m),
        "xyz": Chem.MolToXYZBlock(m),
    }


def geometry_tables(molblock):
    m = Chem.MolFromMolBlock(molblock, removeHs=False)
    conf = m.GetConformer()
    lab = lambda i: f"{m.GetAtomWithIdx(i).GetSymbol()}{i}"

    bonds = []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        s1, s2 = sorted([m.GetAtomWithIdx(i).GetSymbol(), m.GetAtomWithIdx(j).GetSymbol()])
        typ = str(b.GetBondType())
        bonds.append({
            "Bond": f"{lab(i)} - {lab(j)}",
            "Type": typ.title(),
            "Length (A)": round(rdMolTransforms.GetBondLength(conf, i, j), 3),
            "Typical (A)": TYPICAL_BOND.get((s1, s2, typ), "-"),
        })

    angles = []
    for a in m.GetAtoms():
        j = a.GetIdx()
        nbrs = [n.GetIdx() for n in a.GetNeighbors()]
        for x in range(len(nbrs)):
            for y in range(x + 1, len(nbrs)):
                angles.append({
                    "Angle": f"{lab(nbrs[x])} - {lab(j)} - {lab(nbrs[y])}",
                    "Degrees": round(rdMolTransforms.GetAngleDeg(conf, nbrs[x], j, nbrs[y]), 1),
                })

    torsions = []
    for b in m.GetBonds():
        j, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        aj, ak = m.GetAtomWithIdx(j), m.GetAtomWithIdx(k)
        if aj.GetDegree() < 2 or ak.GetDegree() < 2:
            continue
        for ni in aj.GetNeighbors():
            if ni.GetIdx() == k:
                continue
            for nl in ak.GetNeighbors():
                if nl.GetIdx() in (j, ni.GetIdx()):
                    continue
                i, l = ni.GetIdx(), nl.GetIdx()
                torsions.append({
                    "Torsion": f"{lab(i)} - {lab(j)} - {lab(k)} - {lab(l)}",
                    "Degrees": round(rdMolTransforms.GetDihedralDeg(conf, i, j, k, l), 1),
                })
                if len(torsions) >= 300:
                    break
            if len(torsions) >= 300:
                break
        if len(torsions) >= 300:
            break

    return pd.DataFrame(bonds), pd.DataFrame(angles), pd.DataFrame(torsions)


def view_3d(molblock, style, spin, height=460):
    styles = {
        "Ball and stick": '{stick:{radius:0.14}, sphere:{scale:0.28}}',
        "Stick": '{stick:{radius:0.18}}',
        "Space filling": '{sphere:{scale:1.0}}',
        "Wireframe": '{line:{}}',
    }
    spin_js = "v.spin('y', 0.6);" if spin else ""
    html = f"""
    <div id="viewer" style="width:100%;height:{height}px;position:relative;border-radius:8px;overflow:hidden;"></div>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.0.4/3Dmol-min.js"></script>
    <script>
      var v = $3Dmol.createViewer("viewer", {{backgroundColor: "white"}});
      v.addModel({json.dumps(molblock)}, "mol");
      v.setStyle({{}}, {styles[style]});
      v.zoomTo(); {spin_js} v.render();
    </script>
    """
    components.html(html, height=height + 10)


def make_pdf(entry, mol, props, violations, ids):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm)
    story = [Paragraph(f"Molecule report: {entry['name']}", styles["Title"]),
             Paragraph(f"Category: {entry['category']}", styles["Normal"]), Spacer(1, 8)]

    png = io.BytesIO()
    Draw.MolToImage(mol, size=(500, 350)).save(png, format="PNG")
    png.seek(0)
    story += [Image(png, width=100 * mm, height=70 * mm), Spacer(1, 8)]

    story.append(Paragraph("Properties", styles["Heading2"]))
    rows = [["Property", "Value"]] + [[k, str(v)] for k, v in props.items()]
    t = Table(rows, colWidths=[75 * mm, 90 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f6f5c")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6f5")]),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story += [t, Spacer(1, 8),
              Paragraph("Lipinski rule of five: " + ("no violations." if violations == 0
                                                     else f"{violations} violation(s)."), styles["Normal"]),
              Spacer(1, 8), Paragraph("Identifiers", styles["Heading2"])]
    for k in ("Canonical SMILES", "Isomeric SMILES", "InChIKey"):
        story.append(Paragraph(f"<b>{k}:</b> {ids[k]}", styles["Normal"]))
    doc.build(story)
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------

def render_gallery():
    st.title("🧬 ChemVerse")
    st.caption("Browse molecules, view 2D and 3D structures, and explore properties, identifiers and geometry.")

    c1, c2 = st.columns([2, 1])
    q = c1.text_input("Search", placeholder="Search by name, SMILES or category", label_visibility="collapsed")
    cats = ["All categories"] + sorted(CATALOG["category"].unique())
    cat = c2.selectbox("Category", cats, label_visibility="collapsed")

    df = CATALOG
    if cat != "All categories":
        df = df[df["category"] == cat]
    if q:
        mask = df.astype(str).apply(lambda c: c.str.contains(q, case=False, na=False, regex=False)).any(axis=1)
        df = df[mask]

    st.subheader(f"{len(df)} molecule(s)")
    if df.empty:
        st.info("No molecules match your search.")
        return

    cols_per_row = 4
    rows = list(df.itertuples())
    for start in range(0, len(rows), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, row in zip(cols, rows[start:start + cols_per_row]):
            with col.container(border=True):
                mol = Chem.MolFromSmiles(row.smiles)
                if mol is not None:
                    st.markdown(svg_html(mol_svg(mol, 300, 200)), unsafe_allow_html=True)
                else:
                    st.warning("Invalid SMILES")
                st.markdown(f"**{row.name}**")
                st.caption(row.category)
                st.button("Open", key=f"open_{slugify(row.name)}", on_click=open_mol,
                          args=(slugify(row.name),), use_container_width=True)


def render_detail(entry):
    mol = Chem.MolFromSmiles(entry["smiles"])
    st.button("← Back to all molecules", on_click=go_home)
    if mol is None:
        st.error("This SMILES string could not be parsed by RDKit.")
        st.code(entry["smiles"])
        return

    slug = slugify(entry["name"])
    props, violations = compute_props(mol)
    ids = compute_ids(mol, entry["smiles"])
    model3d = build_3d(entry["smiles"])

    h1, h2 = st.columns([3, 1])
    h1.title(entry["name"])
    h1.caption(f"{entry['category']} · {props['Molecular formula']} · {props['Molecular weight (g/mol)']} g/mol")
    try:
        h2.download_button("📄 Download PDF report", make_pdf(entry, mol, props, violations, ids),
                           f"{slug}_report.pdf", "application/pdf", use_container_width=True)
    except Exception as e:
        h2.caption(f"PDF unavailable: {e}")

    t2d, t3d, tprop, tsmi, tgeo = st.tabs(
        ["2D structure", "3D structure", "Properties", "SMILES & identifiers", "Geometry"])

    # ---- 2D ----
    with t2d:
        show_idx = st.checkbox("Show atom indices", value=False)
        st.markdown(svg_html(mol_svg(mol, 640, 440, indices=show_idx), max_width=640), unsafe_allow_html=True)

    # ---- 3D ----
    with t3d:
        if model3d is None:
            st.info("A 3D structure could not be generated for this molecule.")
        else:
            c1, c2 = st.columns([2, 1])
            style = c1.selectbox("Display style", ["Ball and stick", "Stick", "Space filling", "Wireframe"])
            spin = c2.toggle("Auto-rotate", value=False)
            view_3d(model3d["mol"], style, spin)
            st.caption("Drag to rotate, scroll to zoom. The conformer is a computed (ETKDG + force-field) "
                       "prediction, not an experimental structure.")

    # ---- Properties ----
    with tprop:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Mol. weight", props["Molecular weight (g/mol)"])
        m2.metric("LogP", props["LogP (Crippen)"])
        m3.metric("TPSA", props["TPSA (A^2)"])
        m4.metric("H-bond donors", props["H-bond donors"])
        m5.metric("H-bond acceptors", props["H-bond acceptors"])

        if violations == 0:
            st.success("Lipinski rule of five: no violations (drug-like by this rule).")
        else:
            st.warning(f"Lipinski rule of five: {violations} violation(s).")

        table = pd.DataFrame({
            "Property": list(props.keys()),
            "Value": [str(v) for v in props.values()],
            "Meaning": [PROP_MEANING.get(k, "") for k in props.keys()],
        })
        st.dataframe(table, hide_index=True, use_container_width=True, height=min(740, 38 * len(table) + 40))
        st.download_button("Download properties (CSV)", table.to_csv(index=False).encode("utf-8"),
                           f"{slug}_properties.csv", "text/csv")

    # ---- SMILES & identifiers ----
    with tsmi:
        st.subheader("SMILES")
        st.caption("Click the copy icon at the top-right of a box to copy it.")
        st.markdown("**Canonical SMILES**")
        st.code(ids["Canonical SMILES"], language=None)
        if ids["Isomeric SMILES"] != ids["Canonical SMILES"]:
            st.markdown("**Isomeric SMILES (with stereochemistry)**")
            st.code(ids["Isomeric SMILES"], language=None)
        if ids["Input SMILES"] not in (ids["Canonical SMILES"], ids["Isomeric SMILES"]):
            st.markdown("**Catalog SMILES (as written)**")
            st.code(ids["Input SMILES"], language=None)

        st.subheader("InChI")
        st.markdown("**InChI**")
        st.code(ids["InChI"], language=None)
        st.markdown("**InChIKey**")
        st.code(ids["InChIKey"], language=None)

        st.subheader("Download structure files")
        if model3d is None:
            st.info("3D file formats are unavailable because no 3D structure could be generated.")
        else:
            d1, d2, d3, d4 = st.columns(4)
            d1.download_button("MOL (.mol)", model3d["mol"].encode("utf-8"), f"{slug}.mol", "chemical/x-mdl-molfile")
            d2.download_button("SDF (.sdf)", model3d["sdf"].encode("utf-8"), f"{slug}.sdf", "chemical/x-mdl-sdfile")
            d3.download_button("PDB (.pdb)", model3d["pdb"].encode("utf-8"), f"{slug}.pdb", "chemical/x-pdb")
            d4.download_button("XYZ (.xyz)", model3d["xyz"].encode("utf-8"), f"{slug}.xyz", "chemical/x-xyz")

    # ---- Geometry ----
    with tgeo:
        if model3d is None:
            st.info("Geometry needs a 3D structure, which could not be generated.")
        else:
            bonds, angles, torsions = geometry_tables(model3d["mol"])
            st.caption("Measured from the optimised 3D model. Atom labels are element symbol + atom index "
                       "(tick 'Show atom indices' on the 2D tab to match heavy atoms).")
            g1, g2, g3 = st.columns(3)
            with g1:
                st.markdown(f"**Bond lengths** ({len(bonds)})")
                st.dataframe(bonds.astype({"Typical (A)": str}), hide_index=True,
                             use_container_width=True, height=420)
            with g2:
                st.markdown(f"**Bond angles** ({len(angles)})")
                if angles.empty:
                    st.write("No angles (fewer than three bonded atoms).")
                else:
                    st.dataframe(angles, hide_index=True, use_container_width=True, height=420)
            with g3:
                st.markdown(f"**Torsion (dihedral) angles** ({len(torsions)})")
                if torsions.empty:
                    st.write("No torsions (needs four connected atoms).")
                else:
                    st.dataframe(torsions, hide_index=True, use_container_width=True, height=420)

    st.caption("Calculated values are cheminformatics descriptors from RDKit, not experimental measurements.")


# ----------------------------------------------------------------------------
# Sidebar and routing
# ----------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🧬 ChemVerse")
    st.button("🏠 Browse all molecules", on_click=go_home, use_container_width=True)
    st.divider()
    st.markdown("**Open any SMILES**")
    st.text_input("SMILES", key="custom_input", placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O",
                  label_visibility="collapsed")
    st.button("Generate molecule page", on_click=open_custom, use_container_width=True)
    if st.session_state.get("custom_error"):
        st.error("That is not a valid SMILES string.")
    st.divider()
    st.caption(f"{len(CATALOG)} molecules in the catalogue. Add more in molecule.csv.")

selected = st.query_params.get("mol")
if selected:
    entry = get_entry(selected)
    if entry is None:
        st.error("Molecule not found.")
        st.button("← Back to all molecules", on_click=go_home)
    else:
        render_detail(entry)
else:
    render_gallery()
