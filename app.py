st.sidebar.markdown("## 🧬 MolecuScope")
st.sidebar.caption("Molecular exploration workspace")
mode = st.sidebar.radio(
    "Choose a workspace",
    ["Molecule Library", "Search PubChem", "Upload CSV"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Powered by RDKit · PubChem PUG REST · py3Dmol")
st.sidebar.caption("Calculated descriptors are estimates, not experimental measurements.")


# ---------------------------------------------------------------------
# MAIN WORKSPACES
# ---------------------------------------------------------------------
if mode == "Molecule Library":
    library = load_library()
    st.subheader("Molecule Library")
    st.caption(f"Explore {len(library)} molecules from your molecule.csv library.")

    names = library["Name"].astype(str).tolist()
    selected_name = st.selectbox("Select a molecule", names)
    selected_row = library[library["Name"].astype(str) == selected_name].iloc[0]
    show_molecule(selected_name, str(selected_row["SMILES"]), "Selected from your molecule library")

elif mode == "Search PubChem":
    st.subheader("Search PubChem")
    query = st.text_input("Enter a molecule name", placeholder="e.g. caffeine, aspirin, glucose")
    if st.button("Search molecule", type="primary"):
        if not query.strip():
            st.warning("Enter a molecule name to search.")
        else:
            with st.spinner("Searching PubChem..."):
                try:
                    result = pubchem_search(query.strip())
                    smiles = result.get("ConnectivitySMILES") or result.get("SMILES") or result.get("CanonicalSMILES")
                    name = result.get("Title") or query.strip()
                    if not smiles:
                        raise ValueError("PubChem did not return a usable SMILES string.")
                    st.session_state["pubchem_result"] = {
                        "name": name,
                        "smiles": smiles,
                        "cid": result.get("CID"),
                    }
                except requests.RequestException as exc:
                    st.error(f"PubChem request failed: {exc}")
                except Exception as exc:
                    st.error(f"Search failed: {exc}")

    result = st.session_state.get("pubchem_result")
    if result:
        show_molecule(result["name"], result["smiles"], f"PubChem result · CID {result.get('cid', 'not supplied')}")

elif mode == "Upload CSV":
    st.subheader("Upload a molecule CSV")
    st.write("Upload a CSV containing a molecule name column and a SMILES column.")
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            df.columns = [str(c).strip().lower() for c in df.columns]
            name_col = next((c for c in ["name", "molecule", "compound", "title"] if c in df.columns), None)
            smiles_col = next((c for c in ["smiles", "canonicalsmiles", "canonical_smiles"] if c in df.columns), None)
            if not name_col or not smiles_col:
                st.error("CSV must include a name column and a SMILES column.")
            else:
                clean = df[[name_col, smiles_col]].dropna().copy()
                clean.columns = ["Name", "SMILES"]
                clean["Name"] = clean["Name"].astype(str)
                clean["SMILES"] = clean["SMILES"].astype(str)
                if clean.empty:
                    st.warning("No valid molecule rows were found in the CSV.")
                else:
                    st.success(f"Loaded {len(clean)} molecule entries.")
                    choice = st.selectbox("Choose an uploaded molecule", clean["Name"].tolist())
                    row = clean[clean["Name"] == choice].iloc[0]
                    show_molecule(choice, row["SMILES"], "Loaded from uploaded CSV")
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")


# ---------------------------------------------------------------------
# FOOTER (rendered as HTML, not as a code block)
# ---------------------------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center; padding:12px 0 18px 0;">
      <p style="color:#AEB4BA; font-size:12px; margin:4px 0;">
        Molecular Exploration &amp; Analysis Platform
      </p>
      <p style="color:#777F87; font-size:11px; margin:4px 0;">
        Powered by RDKit · PubChem PUG REST · py3Dmol
      </p>
      <p style="color:#777F87; font-size:10px; margin:4px 0;">
        Molecular descriptors are calculated estimates, not experimental measurements.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

