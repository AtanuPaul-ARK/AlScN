#!/usr/bin/env python3

import os
import numpy as np
import pandas as pd
from itertools import combinations
from pymatgen.core import Structure
from generate_nonpolar import generate_nonpolar
from two_vector_angle import vector_angle 

# ============================================================
# USER SETTINGS
# ============================================================

MD_PATH = (
    "/home/atanu/Calculation/VASP/Nitride_ferro/AlScN_DW_Paillard/Calculation/cleaned_data_and_input/"
    "My_cal/new_with_ecut_520/PBE/after_vol_rlx/"
    "001_equilibrium_positions/0.35/monodomain/CONTCAR"
)

DW_PATH = (
    "/home/atanu/Calculation/VASP/Nitride_ferro/AlScN_DW_Paillard/Calculation/cleaned_data_and_input/"
    "My_cal/new_with_ecut_520/PBE/after_vol_rlx/"
    "001_equilibrium_positions/0.35/001/CONTCAR"
)

poscar_noncentro = Structure.from_file(DW_PATH)

NEIGHBOR_CUTOFF = 3.0
n_a, n_b, n_c =  10, 4, 3

half_atoms = (n_a * n_b * n_c * 4) // 2
a_bin_size = 1/(n_a*2)

MD_OUTPUT = "monodomain_bond_geometry.dat"
DW_OUTPUT = "DW_bond_geometry.dat"
DIFF_OUTPUT = "monodomain_minus_DW.dat"

### Read the centro structre and convert then in cart and direct coordinate
generate_nonpolar(path)
poscar_centro_cart    = poscar_centro.cart_coords
poscar_centro_frac    = poscar_centro.frac_coords

# ============================================================
# ANALYZE STRUCTURE
# ============================================================
with open(MD_path/MONO_OUTPUT, "w") as f, open(DW_path/DW_OUTPUT, "w") as fi:

    for i in range(1,n_a*2 + 1):
        a_bin = i * a_bin_size ; a_bin1 = (i - 1) * a_bin_size

        


def analyze_structure(contcar_path):

    print(f"\nReading: {contcar_path}")

    structure = Structure.from_file(contcar_path)

    c_vector = np.array(structure.lattice.matrix[2],dtype=float)
    c_hat = c_vector / np.linalg.norm(c_vector)

    site_results = []

    for i, site in enumerate(structure):

        element = site.specie.symbol

        if element not in ("Al", "Sc"):
            continue

        # Assign layer along the a-axis
        fractional_a = site.frac_coords[0] % 1.0

        layer = min(
            int(np.floor(fractional_a * N_LAYERS)),
            N_LAYERS - 1
        ) + 1

        # ----------------------------------------------------
        # FIND FOUR NEAREST NITROGEN NEIGHBORS
        # ----------------------------------------------------

        neighbors = structure.get_neighbors(
            site,
            NEIGHBOR_CUTOFF
        )

        nitrogen_neighbors = [
            nb for nb in neighbors
            if nb.specie.symbol == "N"
        ]

        nitrogen_neighbors.sort(
            key=lambda nb: nb.nn_distance
        )

        nitrogen_neighbors = nitrogen_neighbors[:4]

        if len(nitrogen_neighbors) != 4:

            print(
                f"WARNING: Atom {i}, element {element}, "
                f"layer {layer}: found "
                f"{len(nitrogen_neighbors)} N neighbors. "
                "Skipping this atom."
            )
            continue

        # ----------------------------------------------------
        # ACTUAL BOND VECTORS AND LENGTHS
        # ----------------------------------------------------

        bonds = []

        for nb in nitrogen_neighbors:

            vector = (
                np.array(nb.coords, dtype=float)
                - np.array(site.coords, dtype=float)
            )

            bond_length = np.linalg.norm(vector)

            # Used only to identify the axial-oriented bond
            alignment = abs(
                np.dot(vector / bond_length, c_hat)
            )

            bonds.append({
                "vector": vector,
                "length": bond_length,
                "alignment": alignment
            })

        # ----------------------------------------------------
        # IDENTIFY ONE AXIAL AND THREE BASAL BONDS
        # ----------------------------------------------------

        axial_index = int(np.argmax([
            bond["alignment"] for bond in bonds
        ]))

        axial_bond = bonds[axial_index]

        basal_bonds = [
            bond for j, bond in enumerate(bonds)
            if j != axial_index
        ]

        # ----------------------------------------------------
        # ACTUAL BOND LENGTHS
        # ----------------------------------------------------

        basal_bond_length = np.mean([
            bond["length"] for bond in basal_bonds
        ])

        axial_bond_length = axial_bond["length"]

        # ----------------------------------------------------
        # AXIAL-BASAL BOND ANGLES
        # ----------------------------------------------------

        axial_basal_angles = [
            calculate_angle(
                axial_bond["vector"],
                basal_bond["vector"]
            )
            for basal_bond in basal_bonds
        ]

        mean_axial_basal_angle = np.mean(axial_basal_angles)

        # ----------------------------------------------------
        # BASAL-BASAL BOND ANGLES
        # ----------------------------------------------------

        basal_basal_angles = [calculate_angle(bond1["vector"],bond2["vector"])
            for bond1, bond2 in combinations(basal_bonds, 2)
        ]

        mean_basal_basal_angle = np.mean(basal_basal_angles )

        # ----------------------------------------------------
        # STORE RESULTS
        # ----------------------------------------------------

        site_results.append({
            "Layer": layer,
            "Element": element,
            "Basal_bond_length_A": basal_bond_length,
            "Axial_bond_length_A": axial_bond_length,
            "Axial_basal_angle_deg": mean_axial_basal_angle,
            "Basal_basal_angle_deg": mean_basal_basal_angle
        })

    if not site_results:
        raise RuntimeError(
            f"No valid Al/Sc sites were analyzed in "
            f"{contcar_path}. Check the structure and cutoff."
        )

    site_df = pd.DataFrame(site_results)

    # --------------------------------------------------------
    # AVERAGE BY LAYER AND ELEMENT
    # --------------------------------------------------------

    properties = [
        "Basal_bond_length_A",
        "Axial_bond_length_A",
        "Axial_basal_angle_deg",
        "Basal_basal_angle_deg"
    ]

    grouped = site_df.groupby(["Layer", "Element"])

    layer_df = grouped[properties].mean()

    counts = grouped.size().rename("Number_of_cations")

    layer_df = pd.concat(
        [layer_df, counts],
        axis=1
    ).reset_index()

    # Include all 20 layers for both Al and Sc
    all_groups = pd.MultiIndex.from_product(
        [range(1, N_LAYERS + 1), ["Al", "Sc"]],
        names=["Layer", "Element"]
    )

    layer_df = (
        layer_df
        .set_index(["Layer", "Element"])
        .reindex(all_groups)
        .reset_index()
    )

    layer_df["Number_of_cations"] = (
        layer_df["Number_of_cations"]
        .fillna(0)
        .astype(int)
    )

    return layer_df.sort_values(
        ["Layer", "Element"]
    ).reset_index(drop=True)


# ============================================================
# WRITE TAB-SEPARATED DAT FILE
# ============================================================

def write_dat(dataframe, filepath):

    dataframe.to_csv(
        filepath,
        sep="\t",
        index=False,
        float_format="%10.4f",
        na_rep="NaN"
    )

    print(f"Saved: {filepath}")

# ============================================================
# MONODOMAIN STRUCTURE
# ============================================================

mono_df = analyze_structure(MONO_PATH)

mono_directory = os.path.dirname(os.path.abspath(MONO_PATH))

mono_output_path = os.path.join(mono_directory, MONO_OUTPUT )

write_dat(mono_df, mono_output_path)

# ============================================================
# DOMAIN-WALL STRUCTURE
# ============================================================

dw_df = analyze_structure(DW_PATH)

dw_directory = os.path.dirname(os.path.abspath(DW_PATH) )

dw_output_path = os.path.join( dw_directory, DW_OUTPUT )

write_dat(dw_df, dw_output_path)

# ============================================================
# MONODOMAIN MINUS DOMAIN WALL
# ============================================================

difference_properties = [
    "Basal_bond_length_A",
    "Axial_bond_length_A",
    "Axial_basal_angle_deg",
    "Basal_basal_angle_deg"
]

mono_compare = mono_df[
    ["Layer", "Element"] + difference_properties
].copy()

dw_compare = dw_df[
    ["Layer", "Element"] + difference_properties
].copy()

mono_compare = mono_compare.rename(
    columns={
        prop: prop + "_Mono"
        for prop in difference_properties
    }
)

dw_compare = dw_compare.rename(
    columns={
        prop: prop + "_DW"
        for prop in difference_properties
    }
)

comparison = pd.merge(
    mono_compare,
    dw_compare,
    on=["Layer", "Element"],
    how="outer"
)

for prop in difference_properties:

    mono_col = prop + "_Mono"
    dw_col = prop + "_DW"

    comparison[prop + "_Mono_minus_DW"] = (
        comparison[mono_col] - comparison[dw_col]
    )

difference_output_path = os.path.join(dw_directory, DIFF_OUTPUT)

write_dat(comparison, difference_output_path)

# ============================================================
# SUMMARY
# ============================================================

print("\nAnalysis completed successfully.")
print(f"Monodomain results: {mono_output_path}")
print(f"Domain-wall results: {dw_output_path}")
print(f"Difference results: {difference_output_path}")
print("Difference convention: Monodomain - DW")
print("Output format: tab-separated .dat")
print("Floating-point precision: 4 decimal places")
