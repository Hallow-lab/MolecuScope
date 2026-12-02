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

        table = pd.DataFrame(
            {
                "Property": list(props.keys()),
                "Value": [str(v) for v in props.values()],
                "Meaning": [PROP_MEANING.get(k, "") for k in props.keys()],
            }
        )
        st.dataframe(table, hide_index=True, use_container_width=True, height=min(740, 38 * len(table) + 40))
        st.download_button(
            "Download properties (CSV)",
            data=table.to_csv(index=False).encode("utf-8"),
            file_name=f"{slug}_properties.csv",
            mime="text/csv",
        )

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
                       "(tick 'Show atom indices' on the 2D tab to match them).")
            g1, g2, g3 = st.columns(3)
            with g1:
                st.markdown(f"**Bond lengths** ({len(bonds)})")
                st.dataframe(bonds.astype({"Typical (A)": str}), hide_index=True, use_container_width=True, height=420)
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


# ----------------------------------------------------------------------------
# Sidebar and routing
# ----------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🧬 ChemVerse")
    st.button("🏠 Browse all molecules", on_click=go_home, use_container_width=True)
    st.divider()
    st.markdown("**Open any SMILES**")
    st.text_input("SMILES", key="custom_input", placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O", label_visibility="collapsed")
    st.button("Generate molecule page", on_click=open_custom, use_container_width=True)
    if st.session_state.get("custom_error"):
        st.error("That is not a valid SMILES string.")
    st.divider()
    st.caption(f"{len(CATALOG)} molecules in the catalogue. Add more in molecules.csv.")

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
