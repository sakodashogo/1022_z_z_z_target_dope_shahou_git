#!/usr/bin/env python3
"""
scripts/design_surrogate_structures.py

key_motifs.jsonで定義されたキーモチーフを効率的に再現する、
計算コストの低い単純な結晶構造（代理構造）を自動設計・探索し、
最適な構造をPOSCAR形式で出力するスクリプト。
三元系モチーフが存在する場合、最適な三元構造が見つからなければ、
ペアごとに最適な構造を探索・出力するフォールバック機能を持つ。
"""
import sys
import json
from pathlib import Path
import argparse
import numpy as np
from itertools import combinations, product, permutations
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Set # Optional, Set を追加
from tqdm import tqdm
import random
import io

# --- ASE (Atomic Simulation Environment) のインポート ---
try:
    from ase import Atoms
    from ase.build import bulk, surface, molecule, make_supercell # make_supercell を追加
    from ase.spacegroup import crystal
    from ase.io import read, write
    from ase.data import covalent_radii, atomic_numbers
    from ase.calculators.lj import LennardJones
    from ase.optimize import BFGS
    from ase.filters import ExpCellFilter
except ImportError:
    print("Error: ASE is required for this script. Please install it (`pip install ase`).", file=sys.stderr)
    sys.exit(1)

# --- プロジェクトルートを解決し、sys.pathに追加 ---
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from hdnnp import config as hdnnp_config

# --- ANSIカラーコード ---
RESET = "\033[0m"
BOLD = "\033[1m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
CYAN = "\033[36m"

# log関数
def log(message, level="INFO", file_handle=None):
    colors = {"INFO": GREEN, "WARN": YELLOW, "ERROR": RED, "DEBUG": CYAN}
    log_entry = f"{colors.get(level, RESET)}[{level}]{RESET} {message}"
    tqdm.write(log_entry, file=sys.stderr)
    if file_handle:
        plain_message = f"[{level}] {message}"
        file_handle.write(plain_message + '\n')

# get_geometry_from_atoms 関数
def get_geometry_from_atoms(atoms: Atoms) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    """
    ASE Atomsオブジェクトから原子間距離と結合角を計算する。
    """
    distances = defaultdict(list)
    angles = defaultdict(list)
    symbols = atoms.get_chemical_symbols()
    n_atoms = len(atoms)

    all_dists = atoms.get_all_distances(mic=True)
    for i, j in combinations(range(n_atoms), 2):
        pair_name = "-".join(sorted([symbols[i], symbols[j]]))
        distances[pair_name].append(all_dists[i, j])

    for j in range(n_atoms):
        neighbors = [i for i in range(n_atoms) if i != j]
        if len(neighbors) < 2:
            continue
        for i, k in combinations(neighbors, 2):
            angle = atoms.get_angle(i, j, k, mic=True)
            center_species = symbols[j]
            neighbor_species = sorted([symbols[i], symbols[k]])
            triplet_name = f"{'-'.join(neighbor_species)}-({center_species})"
            angles[triplet_name].append(angle)
    return distances, angles

# score_structure 関数
def score_structure(atoms: Atoms, target_motifs: dict, structure_name: str, file_handle=None, relevant_elements: Optional[Set[str]] = None) -> float:
    """
    候補構造がターゲットモチーフをどれだけ含んでいるかに基づいてスコアを計算する。
    原子が近すぎる構造にはペナルティを課す。
    relevant_elementsが指定された場合、その元素を含むモチーフのみスコアリング対象とする。
    """
    if len(atoms) == 0:
        return 0.0

    distances, angles = get_geometry_from_atoms(atoms)
    score = 0.0
    min_dist_penalty = 0.0
    close_pairs_info = []

    all_dists = atoms.get_all_distances(mic=True)
    symbols = atoms.get_chemical_symbols()
    for i, j in combinations(range(len(atoms)), 2):
        min_allowed_dist = (covalent_radii[atomic_numbers[symbols[i]]] + covalent_radii[atomic_numbers[symbols[j]]]) * 0.85
        if all_dists[i, j] < min_allowed_dist:
            penalty_value = 100 * (min_allowed_dist - all_dists[i, j])
            min_dist_penalty += penalty_value
            close_pairs_info.append(f"  - Atoms {i}({symbols[i]})-{j}({symbols[j]}): dist={all_dists[i, j]:.3f}Å < {min_allowed_dist:.3f}Å (Penalty: {-penalty_value:.2f})")

    if min_dist_penalty > 0:
        penalty_msg = f"Applying penalty {-min_dist_penalty:.2f} for close atoms in structure '{structure_name}':"
        log(penalty_msg, level="DEBUG", file_handle=file_handle)
        for pair_info in close_pairs_info:
            log(pair_info, level="DEBUG", file_handle=file_handle)
    score -= min_dist_penalty

    motif_contributions = []
    for motif in target_motifs.get("target_distances", []):
        pair_elements = set(motif["pair"].split('-'))
        # 関連元素が指定されていて、モチーフがそれらを含まない場合はスキップ
        if relevant_elements is not None and not pair_elements.issubset(relevant_elements):
            continue
        count = sum(1 for d in distances.get(motif["pair"], []) if motif["range"][0] <= d < motif["range"][1])
        if count > 0:
            contribution = motif["score"] * count
            score += contribution
            motif_contributions.append(f"  - Dist '{motif['pair']}' [{motif['range'][0]:.2f}-{motif['range'][1]:.2f}]: count={count}, score_contrib={contribution:+.2f}")

    for motif in target_motifs.get("target_angles", []):
        triplet_elements = set(motif["triplet"].replace('(','').replace(')','').split('-'))
        # 関連元素が指定されていて、モチーフがそれらを含まない場合はスキップ
        if relevant_elements is not None and not triplet_elements.issubset(relevant_elements):
            continue
        count = sum(1 for a in angles.get(motif["triplet"], []) if motif["range"][0] <= a < motif["range"][1])
        if count > 0:
            contribution = motif["score"] * count
            score += contribution
            motif_contributions.append(f"  - Angle '{motif['triplet']}' [{motif['range'][0]:.1f}-{motif['range'][1]:.1f}]: count={count}, score_contrib={contribution:+.2f}")

    final_score = score

    if motif_contributions:
        log_prefix = f"Motif contributions for '{structure_name}'"
        if relevant_elements:
             log_prefix += f" (filtered for {relevant_elements})"
        log(log_prefix + ":", level="DEBUG", file_handle=file_handle)
        for contrib_info in motif_contributions:
            log(contrib_info, level="DEBUG", file_handle=file_handle)

    return final_score


# === 構造生成関数 (既存のもの) ===
def generate_elemental_candidates(species_list: List[str]):
    """1) 元素金属・単体の代表相"""
    crystal_structures = ['fcc', 'bcc', 'hcp', 'sc', 'diamond', 'a7', 'a10', 'a11', 'a12'] # 基本格子+α
    lattice_constants = np.linspace(2.5, 6.0, 10) # 範囲と刻みを調整
    log("Generating 1-component candidates (Elemental Phases)...", level="DEBUG")

    for crystal, element, a in product(crystal_structures, species_list, lattice_constants):
        try:
            atoms = None; name_suffix = f"{element}_{crystal}_a{a:.2f}"
            if crystal == 'hcp':
                # HCPのc/a比バリエーション
                for ca_ratio in [1.587, 1.633, 1.8]: # Mg, Ideal, Zn
                    atoms = bulk(element, 'hcp', a=a, c=a*ca_ratio)
                    yield atoms, f"{element}_{crystal}_a{a:.2f}_ca{ca_ratio:.3f}"
            elif crystal == 'a7': # As型 (Rhombohedral)
                atoms = crystal('As', basis=[(0.226, 0.226, 0.226)], spacegroup=166,
                                cellpar=[4.13, 4.13, 4.13, 58.0, 58.0, 58.0])
                atoms.set_chemical_symbols([element] * len(atoms))
                atoms.set_cell(atoms.cell * (a/4.13), scale_atoms=True)
                yield atoms, f"{element}_A7_scaled_a{a:.2f}"
            elif crystal == 'a10': # β-Sn (Tetragonal)
                 atoms = bulk(element, crystalstructure='a10', a=a, c=a*0.546)
                 yield atoms, f"{element}_A10_a{a:.2f}"
            else:
                atoms = bulk(element, crystalstructure=crystal, a=a, cubic=(crystal in ['fcc','bcc','sc','diamond']))
                if atoms: yield atoms, name_suffix
        except Exception as e:
            continue

def generate_simple_prototype_candidates(species_list: List[str]):
    """2) 単純原型構造 (二元系中心)"""
    lattice_constants = np.linspace(3.0, 7.0, 10)
    log("Generating 2-component candidates (Simple Prototypes)...", level="DEBUG")
    if len(species_list) < 2: return

    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
        # 1:1 化学量論
        for crystal_type in ['rocksalt', 'cscl', 'zincblende', 'wurtzite', 'nias']:
            try:
                atoms = None; name_suffix = f"{el1}{el2}_{crystal_type}_a{a:.2f}"
                if crystal_type == 'wurtzite':
                    atoms = bulk(f'{el1}{el2}', crystalstructure=crystal_type, a=a, c=a*1.633)
                elif crystal_type == 'nias':
                    atoms = bulk(f'{el1}{el2}', crystalstructure=crystal_type, a=a, c=a*1.3)
                else:
                    atoms = bulk(f'{el1}{el2}', crystalstructure=crystal_type, a=a, cubic=(crystal_type != 'wurtzite'))
                if atoms: yield atoms, name_suffix
                if crystal_type not in ['cscl']:
                     atoms_rev = atoms.copy(); atoms_rev.set_chemical_symbols([el2 if s==el1 else el1 for s in atoms.get_chemical_symbols()])
                     yield atoms_rev, f"{el2}{el1}_{crystal_type}_a{a:.2f}"
            except Exception as e:
                continue
        # 1:2 or 2:1 化学量論
        for crystal_type in ['fluorite', 'rutile']:
            try:
                stoich = f'{el1}{el2}2'; name_suffix = f"{stoich}_{crystal_type}_a{a:.2f}"
                if crystal_type == 'rutile':
                    atoms = bulk(stoich, crystalstructure='rutile', a=a, c=a*0.644)
                else:
                    atoms = bulk(stoich, crystalstructure='fluorite', a=a, cubic=True)
                if atoms: yield atoms, name_suffix
                stoich_rev = f'{el2}{el1}2'; name_suffix_rev = f"{stoich_rev}_{crystal_type}_a{a:.2f}"
                if crystal_type == 'rutile':
                     atoms_rev = bulk(stoich_rev, crystalstructure='rutile', a=a, c=a*0.644)
                else:
                     atoms_rev = bulk(stoich_rev, crystalstructure='fluorite', a=a, cubic=True)
                if atoms_rev: yield atoms_rev, name_suffix_rev
            except Exception as e:
                continue
        # 2:3 or 3:2 化学量論 (Corundum)
        try:
             stoich = f'{el1}2{el2}3'; name_suffix = f"{stoich}_corundum_a{a:.2f}"
             atoms = bulk(stoich, crystalstructure='corundum', a=a, c=a*2.7)
             if atoms: yield atoms, name_suffix
             stoich_rev = f'{el2}2{el1}3'; name_suffix_rev = f"{stoich_rev}_corundum_a{a:.2f}"
             atoms_rev = bulk(stoich_rev, crystalstructure='corundum', a=a, c=a*2.7)
             if atoms_rev: yield atoms_rev, name_suffix_rev
        except Exception as e:
             pass

def generate_intermetallic_candidates(species_list: List[str]):
    """3) 金属間化合物の規則相・ホイスラー群"""
    lattice_constants = np.linspace(3.5, 6.5, 8)
    log("Generating candidates (Intermetallics & Heuslers)...", level="DEBUG")
    # L10, L12
    if len(species_list) >= 2:
        for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
            try: atoms = bulk(f'{el1}{el2}', 'L1_0', a=a); yield atoms, f"{el1}{el2}_L10_a{a:.2f}"
            except Exception: pass
            try: atoms1 = bulk(f'{el1}3{el2}', 'L1_2', a=a); yield atoms1, f"{el1}3{el2}_L12_a{a:.2f}"
            except Exception: pass
            try: atoms2 = bulk(f'{el2}3{el1}', 'L1_2', a=a); yield atoms2, f"{el2}3{el1}_L12_a{a:.2f}"
            except Exception: pass
    # D03, D022, D019
    if len(species_list) >= 2:
         for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
             try: atoms = bulk(f'{el1}3{el2}', 'D0_3', a=a); yield atoms, f"{el1}3{el2}_D03_a{a:.2f}"
             except Exception: pass
             try: atoms = bulk(f'{el2}3{el1}', 'D0_3', a=a); yield atoms, f"{el2}3{el1}_D03_a{a:.2f}"
             except Exception: pass
             try: atoms = bulk(f'{el1}3{el2}', crystalstructure='D0_22', a=a, c=a*2.0); yield atoms, f"{el1}3{el2}_D022_a{a:.2f}"
             except Exception: pass
             try: atoms = bulk(f'{el2}3{el1}', crystalstructure='D0_22', a=a, c=a*2.0); yield atoms, f"{el2}3{el1}_D022_a{a:.2f}"
             except Exception: pass
             try: atoms = bulk(f'{el1}3{el2}', crystalstructure='D0_19', a=a, c=a*0.8); yield atoms, f"{el1}3{el2}_D019_a{a:.2f}"
             except Exception: pass
             try: atoms = bulk(f'{el2}3{el1}', crystalstructure='D0_19', a=a, c=a*0.8); yield atoms, f"{el2}3{el1}_D019_a{a:.2f}"
             except Exception: pass
    # Heusler (L21, C1b)
    if len(species_list) >= 3:
        log(f"DEBUG: Generating Heusler candidates for {species_list}...", level="DEBUG")
        for (el1, el2, el3), a in product(permutations(species_list, 3), lattice_constants):
            try: formula = f'{el1}2{el2}{el3}'; log(f"DEBUG: Trying L21: {formula} with a={a:.2f}", level="DEBUG"); atoms = bulk(formula, 'L2_1', a=a); yield atoms, f"{formula}_L21_a{a:.2f}"; log(f"DEBUG: Successfully generated L21: {formula}", level="DEBUG")
            except Exception as e_l21: log(f"DEBUG: Failed L21: {formula} with a={a:.2f}: {e_l21}", level="DEBUG")
            try: formula = f'{el1}{el2}{el3}'; log(f"DEBUG: Trying C1b: {formula} with a={a:.2f}", level="DEBUG"); atoms = bulk(formula, 'C1b', a=a); yield atoms, f"{formula}_C1b_a{a:.2f}"; log(f"DEBUG: Successfully generated C1b: {formula}", level="DEBUG")
            except Exception as e_c1b: log(f"DEBUG: Failed C1b: {formula} with a={a:.2f}: {e_c1b}", level="DEBUG")

def generate_tcp_candidates(species_list: List[str]):
    """4) TCP（Frank–Kasper）・関連相"""
    lattice_constants_a = np.linspace(4.0, 9.0, 5)
    lattice_constants_c = np.linspace(4.0, 9.0, 5)
    log("Generating candidates (TCP Phases)...", level="DEBUG")
    if len(species_list) < 2: return
    for (el1, el2), a, c in product(combinations(species_list, 2), lattice_constants_a, lattice_constants_c):
        # A15 (Cr3Si type)
        try: atoms1 = bulk(f'{el1}3{el2}', 'A15', a=a); yield atoms1, f"{el1}3{el2}_A15_a{a:.2f}"
        except Exception: pass
        try: atoms2 = bulk(f'{el2}3{el1}', 'A15', a=a); yield atoms2, f"{el2}3{el1}_A15_a{a:.2f}"
        except Exception: pass

def generate_laves_candidates(species_list: List[str]):
    """5) ラーベス相（C14/C15/C36）"""
    lattice_constants = np.linspace(4.0, 8.0, 8)
    log("Generating candidates (Laves Phases)...", level="DEBUG")
    if len(species_list) < 2: return
    for (el1, el2), a in product(combinations(species_list, 2), lattice_constants):
        stoich = f'{el1}{el2}2'; stoich_rev = f'{el2}{el1}2'
        try: atoms = bulk(stoich, 'C14', a=a, c=a*1.633); yield atoms, f"{stoich}_C14_a{a:.2f}"
        except Exception: pass
        try: atoms_rev = bulk(stoich_rev, 'C14', a=a, c=a*1.633); yield atoms_rev, f"{stoich_rev}_C14_a{a:.2f}"
        except Exception: pass
        try: atoms = bulk(stoich, 'C15', a=a); yield atoms, f"{stoich}_C15_a{a:.2f}"
        except Exception: pass
        try: atoms_rev = bulk(stoich_rev, 'C15', a=a); yield atoms_rev, f"{stoich_rev}_C15_a{a:.2f}"
        except Exception: pass


# === 新規追加: 合金ドープ系の生成関数 ===
def generate_doped_alloy_candidates(species_list: List[str]):
    """6) 合金への単一原子ドープ系 (スーパーセルを使用)"""
    base_structures_mono = ['fcc', 'bcc']
    base_structures_binary = ['L1_0', 'L1_2']
    supercell_matrices = {
        "211": [[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        "221": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
        "222": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
    }
    lattice_constants = np.linspace(3.0, 5.0, 5)
    log("Generating candidates (Single-Doped Alloys)...", level="DEBUG")
    if len(species_list) < 2: return

    # Case 1: 単純金属へのドープ
    for host_element in species_list:
        dopant_elements = [el for el in species_list if el != host_element]
        if not dopant_elements: continue
        for base_crystal, a, dopant_element, (sc_name, sc_matrix) in product(
            base_structures_mono, lattice_constants, dopant_elements, supercell_matrices.items()
        ):
            try:
                unit_cell = bulk(host_element, crystalstructure=base_crystal, a=a, cubic=(base_crystal in ['fcc', 'bcc']))
                if not unit_cell: continue
                super_cell = make_supercell(unit_cell, sc_matrix)
                if not super_cell or len(super_cell) == 0: continue
                doped_cell = super_cell.copy()
                doped_cell[0].symbol = dopant_element
                name = f"{host_element}_{base_crystal}_a{a:.2f}_doped_{dopant_element}_sc{sc_name}"
                yield doped_cell, name
            except Exception as e:
                log(f"DEBUG: Failed generating doped mono {base_crystal} for {host_element} (doped {dopant_element}) a={a:.2f}, sc={sc_name}: {e}", level="DEBUG")
                continue

    # Case 2: 二元合金へのドープ
    if len(species_list) >= 3:
        for (el1, el2), base_crystal, a, (sc_name, sc_matrix) in product(
            combinations(species_list, 2), base_structures_binary, lattice_constants, supercell_matrices.items()
        ):
            dopant_elements = [el for el in species_list if el not in [el1, el2]]
            if not dopant_elements: continue
            formulas_to_try = []
            if base_crystal == 'L1_0': formulas_to_try = [f"{el1}{el2}", f"{el2}{el1}"]
            elif base_crystal == 'L1_2': formulas_to_try = [f"{el1}3{el2}", f"{el2}3{el1}", f"{el1}{el2}3", f"{el2}{el1}3"]

            for formula, dopant_element in product(formulas_to_try, dopant_elements):
                try:
                    unit_cell = bulk(formula, base_crystal, a=a)
                    if not unit_cell: continue
                    super_cell = make_supercell(unit_cell, sc_matrix)
                    if not super_cell or len(super_cell) == 0: continue
                    doped_cell = super_cell.copy()
                    doped_cell[0].symbol = dopant_element
                    name = f"{formula}_{base_crystal}_a{a:.2f}_doped_{dopant_element}_sc{sc_name}"
                    yield doped_cell, name
                except Exception as e:
                    log(f"DEBUG: Failed generating doped binary {base_crystal} for {formula} (doped {dopant_element}) a={a:.2f}, sc={sc_name}: {e}", level="DEBUG")
                    continue


# === 新規追加: 斜方晶系の生成関数 ===
def generate_orthorhombic_candidates(species_list: List[str]):
    """7) 代表的な斜方晶系プロトタイプ構造"""
    lattice_constants_a = np.linspace(3.0, 7.0, 4)
    lattice_constants_b = np.linspace(3.0, 7.0, 4)
    lattice_constants_c = np.linspace(3.0, 7.0, 4)
    log("Generating candidates (Orthorhombic Prototypes)...", level="DEBUG")
    if len(species_list) < 1: return

    # --- α-Uranium (A20, spacegroup 63, Cmcm) ---
    for element, a, b, c in product(species_list, lattice_constants_a, lattice_constants_b, lattice_constants_c):
        try:
            atoms = crystal(element, basis=[(0, 0.105, 0.25)], spacegroup=63,
                            cellpar=[a, b, c, 90, 90, 90], onduplicates='replace') # onduplicates追加
            if atoms: yield atoms, f"{element}_alphaU_a{a:.2f}_b{b:.2f}_c{c:.2f}"
        except Exception as e:
            log(f"DEBUG: Failed generating alpha-U for {element} abc={a:.2f},{b:.2f},{c:.2f}: {e}", level="DEBUG")

    # --- Cementite (Fe3C, D011, spacegroup 62, Pnma) ---
    if len(species_list) >= 2:
        for (el1, el2), a, b, c in product(combinations(species_list, 2), lattice_constants_a, lattice_constants_b, lattice_constants_c):
            # A3B 組成
            basis_A3B = [(0.18, 0.25, 0.04), (0.04, 0.56, 0.33)] # AのWyckoffサイト (4c, 8d) の代表座標の近似値
            basis_B = [(0.43, 0.25, 0.17)] # BのWyckoffサイト (4c) の代表座標の近似値
            try: # el1=A, el2=B (A3B)
                atoms_A3B = crystal([el1]*2 + [el2], basis=basis_A3B + basis_B, spacegroup=62,
                                  cellpar=[a, b, c, 90, 90, 90], onduplicates='replace', primitive_cell=True) # primitive_cell=Trueを追加してみる
                if atoms_A3B: yield atoms_A3B, f"{el1}3{el2}_Cementite_a{a:.2f}_b{b:.2f}_c{c:.2f}"
            except Exception as e:
                log(f"DEBUG: Failed generating Cementite A3B ({el1}3{el2}) abc={a:.2f},{b:.2f},{c:.2f}: {e}", level="DEBUG")
            try: # el1=B, el2=A (B3A)
                atoms_B3A = crystal([el2]*2 + [el1], basis=basis_A3B + basis_B, spacegroup=62,
                                  cellpar=[a, b, c, 90, 90, 90], onduplicates='replace', primitive_cell=True)
                if atoms_B3A: yield atoms_B3A, f"{el2}3{el1}_Cementite_a{a:.2f}_b{b:.2f}_c{c:.2f}"
            except Exception as e:
                log(f"DEBUG: Failed generating Cementite B3A ({el2}3{el1}) abc={a:.2f},{b:.2f},{c:.2f}: {e}", level="DEBUG")

    # --- CrB (B33, spacegroup 63, Cmcm) ---
    # Basis: Cr at (0, y1, 1/4), B at (0, y2, 1/4)
    if len(species_list) >= 2:
        y_coords = np.linspace(0.1, 0.4, 3) # y座標のバリエーション
        for (el1, el2), a, b, c, y1, y2 in product(
            combinations(species_list, 2), lattice_constants_a, lattice_constants_b, lattice_constants_c, y_coords, y_coords
        ):
            if abs(y1 - y2) < 0.05: continue # 原子が重なりすぎるのを避ける
            try:
                atoms = crystal([el1, el2], basis=[(0, y1, 0.25), (0, y2, 0.25)], spacegroup=63,
                                cellpar=[a, b, c, 90, 90, 90], onduplicates='replace')
                if atoms: yield atoms, f"{el1}{el2}_CrB_a{a:.2f}_b{b:.2f}_c{c:.2f}_y{y1:.2f}_{y2:.2f}"
            except Exception as e:
                 log(f"DEBUG: Failed generating CrB for {el1}{el2} abc={a:.2f},{b:.2f},{c:.2f}, y={y1:.2f},{y2:.2f}: {e}", level="DEBUG")

    # --- Cu3Ti (D0a, spacegroup 63, Cmcm) ---
    # Basis: Cu1 at (0, y1, 1/4), Cu2 at (x, y, z), Ti at (0, y2, 1/4)
    # 座標は複雑なので、ここでは省略または近似値を使う。
    # crystal関数での定義は可能だが、正確なbasis座標の調査が必要。

# --- ここまで構造生成関数 ---


# get_covalent_radius 関数
def get_covalent_radius(symbol: str) -> float:
    try: return covalent_radii[atomic_numbers[symbol]]
    except (KeyError, IndexError): return 1.2

# build_cluster_from_motifs 関数
def build_cluster_from_motifs(top_motifs: List[Dict], box_size: float = 20.0, max_atoms: int = 50) -> Tuple[Atoms, str]:
    """
    スコア上位の複数のキーモチーフを順次満たすようにクラスタを生成する。
    """
    log("Building cluster directly from top motifs...", level="INFO")
    if not top_motifs: raise ValueError("Top motifs list is empty.")

    atoms = Atoms(cell=[box_size, box_size, box_size], pbc=True)
    name_parts = []
    added_motif_identifiers = set()

    # 1. 最初のモチーフを配置
    initial_motif = top_motifs[0]
    motif_id = f"{initial_motif['type']}_{initial_motif.get('pair', initial_motif.get('triplet'))}_{initial_motif['range'][0]:.2f}_{initial_motif['range'][1]:.2f}"
    if initial_motif['type'] == 'distance':
        pair = initial_motif["pair"]; dist = np.mean(initial_motif["range"]); el1, el2 = pair.split('-')
        atoms.extend(Atoms([el1, el2], positions=[(0, 0, 0), (dist, 0, 0)])); name_parts.append(f"{pair}_d{dist:.2f}")
        added_motif_identifiers.add(motif_id)
    elif initial_motif['type'] == 'angle':
        triplet_str = initial_motif["triplet"]; angle_deg = np.mean(initial_motif["range"]); angle_rad = np.deg2rad(angle_deg)
        parts = triplet_str.replace('(', '').replace(')', '').split('-'); center_el, neighbor_els = parts[-1], parts[:-1]
        d = np.mean([get_covalent_radius(s) for s in [center_el] + neighbor_els]) * 2.0
        pos1 = [d, 0, 0]; pos2 = [d * np.cos(angle_rad), d * np.sin(angle_rad), 0]
        atoms.extend(Atoms([neighbor_els[0], center_el, neighbor_els[1]], positions=[pos1, (0, 0, 0), pos2])); name_parts.append(f"{triplet_str}_a{angle_deg:.1f}")
        added_motif_identifiers.add(motif_id)
    atoms.center(about=(box_size/2, box_size/2, box_size/2))

    # 2. 残りのモチーフを追加
    num_placement_attempts = 100
    added_count = 0
    for motif in top_motifs[1:]:
        if len(atoms) >= max_atoms: break
        motif_id = f"{motif['type']}_{motif.get('pair', motif.get('triplet'))}_{motif['range'][0]:.2f}_{motif['range'][1]:.2f}"
        if motif_id in added_motif_identifiers: continue

        added_this_motif = False
        for _ in range(num_placement_attempts):
            if not len(atoms): continue
            anchor_idx = np.random.randint(len(atoms)); anchor_symbol = atoms.get_chemical_symbols()[anchor_idx]
            anchor_pos = atoms.positions[anchor_idx]
            pos_to_add, new_atom_symbol = None, None
            try:
                if motif['type'] == 'distance':
                    pair_elements = motif['pair'].split('-'); target_dist = np.mean(motif['range'])
                    if anchor_symbol == pair_elements[0]: new_atom_symbol = pair_elements[1]
                    elif anchor_symbol == pair_elements[1]: new_atom_symbol = pair_elements[0]
                    else: continue
                    rand_vec = np.random.randn(3); norm = np.linalg.norm(rand_vec)
                    if norm < 1e-6: continue
                    rand_vec /= norm; pos_to_add = anchor_pos + rand_vec * target_dist
                elif motif['type'] == 'angle':
                    triplet_parts = motif['triplet'].replace('(', '').replace(')', '').split('-'); center_el, neighbor_els = triplet_parts[-1], triplet_parts[:-1]
                    target_angle_rad = np.deg2rad(np.mean(motif['range']))
                    if anchor_symbol != center_el: continue
                    potential_neighbors = []
                    current_symbols = atoms.get_chemical_symbols()
                    for i in range(len(atoms)):
                        if i == anchor_idx or current_symbols[i] not in neighbor_els: continue
                        dist_vec = atoms.positions[i] - anchor_pos
                        dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell
                        cutoff_dist = (get_covalent_radius(anchor_symbol) + get_covalent_radius(current_symbols[i])) * 1.5
                        if np.linalg.norm(dist_vec) < cutoff_dist: potential_neighbors.append(i)
                    if not potential_neighbors: continue
                    neighbor_idx = random.choice(potential_neighbors); neighbor_symbol = current_symbols[neighbor_idx]
                    new_atom_symbol = next((s for s in neighbor_els if s != neighbor_symbol), neighbor_els[0])
                    v1 = atoms.positions[neighbor_idx] - anchor_pos
                    v1 -= atoms.cell.scaled_positions(v1).round() @ atoms.cell
                    norm_v1 = np.linalg.norm(v1)
                    if norm_v1 < 1e-6: continue
                    # 3D回転のための軸と角度を計算 (より安定な方法)
                    axis = np.cross(v1, np.random.randn(3)); norm_axis = np.linalg.norm(axis)
                    if norm_axis < 1e-6: axis = np.cross(v1, [0,0,1]); norm_axis = np.linalg.norm(axis)
                    if norm_axis < 1e-6: axis = np.cross(v1, [0,1,0]); norm_axis = np.linalg.norm(axis)
                    if norm_axis < 1e-6: continue # v1がゼロベクトルに近い場合はスキップ
                    axis /= norm_axis

                    target_dist_new = (get_covalent_radius(anchor_symbol) + get_covalent_radius(new_atom_symbol)) # 結合距離目安
                    v_new_dir = v1 / norm_v1 # v1の単位ベクトル

                    # Rodrigues' rotation formula を使って v_new_dir を axis 周りに target_angle_rad 回転
                    # これは v1 と v_new の間の角度が target_angle_rad になるように v_new の方向を決める
                    # 正確には、v1と同じ平面内で回転させる必要がある。
                    # v1 に垂直なベクトルを生成
                    v_perp = np.random.randn(3)
                    v_perp -= v_perp.dot(v1) * v1 / norm_v1**2
                    v_perp /= np.linalg.norm(v_perp)

                    v_new_rotated_dir = v_new_dir * np.cos(target_angle_rad) + v_perp * np.sin(target_angle_rad)
                    v_new = target_dist_new * v_new_rotated_dir
                    pos_to_add = anchor_pos + v_new

            except Exception as e_pos:
                 log(f"Error calculating position for motif {motif_id}: {e_pos}", level="DEBUG")
                 continue

            # 原子が近すぎないかチェックして追加
            if pos_to_add is not None and new_atom_symbol is not None:
                too_close = False; min_dist_allowed_factor = 0.80
                for existing_idx, existing_pos in enumerate(atoms.positions):
                    dist_vec = pos_to_add - existing_pos
                    dist_vec -= atoms.cell.scaled_positions(dist_vec).round() @ atoms.cell
                    dist_sq = np.dot(dist_vec, dist_vec)
                    min_r1 = get_covalent_radius(new_atom_symbol); min_r2 = get_covalent_radius(atoms.get_chemical_symbols()[existing_idx])
                    min_dist_allowed = (min_r1 + min_r2) * min_dist_allowed_factor
                    if dist_sq < min_dist_allowed**2: too_close = True; break
                if not too_close:
                    atoms.append(new_atom_symbol); atoms.positions[-1] = pos_to_add % np.diag(atoms.cell)
                    added_this_motif = True; break
        if added_this_motif:
            name_parts.append(motif.get('pair', motif.get('triplet')).replace('(','').replace(')',''))
            added_motif_identifiers.add(motif_id); added_count += 1

    log(f"Added {added_count} motifs to the initial cluster.", level="INFO")
    unique_name_parts = []; seen_parts = set()
    for part in name_parts:
        if part not in seen_parts: unique_name_parts.append(part); seen_parts.add(part)
    name = "cluster_from_" + "_".join(unique_name_parts[:4])
    return atoms, name


def main():
    parser = argparse.ArgumentParser(description="Design surrogate structures to match key motifs.")
    parser.add_argument('--checkpoint-dir', '-c', type=Path, required=True, help="Path to the experiment's checkpoint directory containing key_motifs.json.")
    args = parser.parse_args()

    score_log_file_handle = None
    score_log_path = args.checkpoint_dir / "template_scores.log"
    saved_files_count = 0

    try:
        score_log_path.parent.mkdir(parents=True, exist_ok=True)
        score_log_file_handle = io.open(score_log_path, 'w', encoding='utf-8')
        log(f"Logging all template scores to: {score_log_path}", file_handle=score_log_file_handle)

        log("Using scoring function 'score_structure' based on the formula:", file_handle=score_log_file_handle)
        log("  Score(S) = [ Σ_{m_d ∈ TargetDistances} Count(m_d, S) * Score(m_d)", file_handle=score_log_file_handle)
        log("             + Σ_{m_a ∈ TargetAngles} Count(m_a, S) * Score(m_a) ]", file_handle=score_log_file_handle)
        log("             - Penalty(S)", file_handle=score_log_file_handle)
        log("  Where:", file_handle=score_log_file_handle)
        log("    S: Candidate structure", file_handle=score_log_file_handle)
        log("    TargetDistances/Angles: Set of target distance/angle motifs from key_motifs.json", file_handle=score_log_file_handle)
        log("    Count(m, S): Number of times motif m occurs in structure S", file_handle=score_log_file_handle)
        log("    Score(m): The 'score' value for motif m from key_motifs.json", file_handle=score_log_file_handle)
        log("    Penalty(S): Penalty term applied if atoms in S are too close", file_handle=score_log_file_handle)

        key_motifs_path = args.checkpoint_dir / "key_motifs.json"
        output_dir = args.checkpoint_dir / "dft_candidates"
        output_dir.mkdir(parents=True, exist_ok=True)
        if not key_motifs_path.exists():
            raise FileNotFoundError(f"key_motifs.json not found in '{args.checkpoint_dir}'. Please run extract_key_motifs.py first.")
        with open(key_motifs_path, 'r', encoding='utf-8') as f: target_motifs = json.load(f)

        config_used_path = args.checkpoint_dir / "config_used.json"
        if not config_used_path.exists():
            raise FileNotFoundError(f"config_used.json not found in '{args.checkpoint_dir}'. Cannot proceed.")
        with open(config_used_path, 'r', encoding='utf-8') as f: config_data = json.load(f)
        SPECIES = config_data.get('SPECIES', [])
        if not SPECIES:
            raise ValueError("SPECIES not defined in config_used.json.")

        required_elements = set()
        for motif in target_motifs.get("target_distances", []):
            elements = motif["pair"].split('-')
            required_elements.update(elements)
        for motif in target_motifs.get("target_angles", []):
            elements = motif["triplet"].replace('(', '').replace(')', '').split('-')
            required_elements.update(elements)
        log(f"Required elements based on key motifs: {required_elements}", "INFO", file_handle=score_log_file_handle)

        log("Starting surrogate structure design and search...", file_handle=score_log_file_handle)

        best_structure_overall, best_score_overall, best_name_overall = None, -np.inf, ""

        # === 候補構造生成器のリスト ===
        candidate_generators = [
            generate_elemental_candidates(SPECIES),
            generate_simple_prototype_candidates(SPECIES),
            generate_intermetallic_candidates(SPECIES),
            generate_tcp_candidates(SPECIES),
            generate_laves_candidates(SPECIES),
            generate_doped_alloy_candidates(SPECIES), # <<< 合金ドープ系を追加
            generate_orthorhombic_candidates(SPECIES), # <<< 斜方晶系を追加
        ]

        # === 全てのテンプレートを探索 ===
        log("Step 1: Searching all crystal templates...", "INFO", file_handle=score_log_file_handle)
        total_candidates = 0
        scored_candidates = 0
        for generator_func in candidate_generators:
            generator_name = generator_func.__name__.replace('generate_', '').replace('_candidates', '')
            log(f"  -> Scoring templates from: {generator_name}", "INFO", file_handle=score_log_file_handle)
            pbar_desc = f"Scoring {generator_name}"
            try:
                candidate_count_in_gen = 0
                for atoms, name in tqdm(generator_func, desc=pbar_desc, leave=False):
                    candidate_count_in_gen += 1
                    total_candidates += 1
                    structure_elements = set(atoms.get_chemical_symbols())
                    if not required_elements.intersection(structure_elements):
                        log(f"Skipping '{name}': Does not contain any required elements {required_elements}. Found: {structure_elements}", "DEBUG", file_handle=score_log_file_handle)
                        if score_log_file_handle:
                            score_log_file_handle.write(f"Candidate: {name}, Score: SKIPPED (no required elements)\n")
                        continue

                    relaxed_atoms = atoms.copy()
                    try:
                        relaxed_atoms.calc = LennardJones()
                        uf = ExpCellFilter(relaxed_atoms)
                        opt = BFGS(uf, logfile=None)
                        opt.run(fmax=1.0, steps=15)
                    except Exception as e:
                        log(f"Pre-relaxation failed for {name}: {e}", level="WARN", file_handle=score_log_file_handle)
                        relaxed_atoms = atoms

                    score = score_structure(relaxed_atoms, target_motifs, name, file_handle=score_log_file_handle)
                    scored_candidates += 1
                    if score_log_file_handle:
                        score_log_file_handle.write(f"Candidate: {name}, Score: {score:.4f}\n")
                    if score > best_score_overall:
                        best_score_overall = score
                        best_structure_overall = relaxed_atoms.copy()
                        best_name_overall = name
                        log(f"  ** New overall best template found: {best_name_overall} (Score: {best_score_overall:.4f}) **", "INFO", file_handle=score_log_file_handle)

                if candidate_count_in_gen == 0:
                     log(f"  -> No candidates generated by {generator_name}.", "DEBUG", file_handle=score_log_file_handle)
            except Exception as gen_e:
                 log(f"Error during candidate generation for {generator_name}: {gen_e}", "ERROR", file_handle=score_log_file_handle)
                 continue

        log(f"Finished searching {total_candidates} template structures. Scored {scored_candidates} candidates.", "INFO", file_handle=score_log_file_handle)
        log(f"Overall best score from templates: {best_score_overall:.4f} ({best_name_overall})", "INFO", file_handle=score_log_file_handle)

        # --- ステップ2: クラスタ生成・評価 ---
        log("Step 2: Building and scoring a direct cluster from key motifs...", "INFO", file_handle=score_log_file_handle)
        all_motifs = target_motifs.get("target_distances", []) + target_motifs.get("target_angles", [])
        if not all_motifs:
            log("No key motifs found. Cannot generate a cluster.", level="WARN", file_handle=score_log_file_handle)
        else:
            all_motifs.sort(key=lambda x: x.get("score", 0), reverse=True)
            try:
                cluster_structure, cluster_name = build_cluster_from_motifs(all_motifs[:10], max_atoms=30)
                relaxed_cluster = cluster_structure.copy()
                try:
                    relaxed_cluster.calc = LennardJones()
                    opt = BFGS(relaxed_cluster, logfile=None)
                    opt.run(fmax=1.0, steps=20)
                except Exception as e:
                    log(f"Pre-relaxation failed for cluster {cluster_name}: {e}", level="WARN", file_handle=score_log_file_handle)
                    relaxed_cluster = cluster_structure
                cluster_score = score_structure(relaxed_cluster, target_motifs, cluster_name, file_handle=score_log_file_handle)
                log(f"  - Candidate (Cluster): '{cluster_name}', Score: {cluster_score:.4f}", level="INFO", file_handle=score_log_file_handle)
                if score_log_file_handle:
                    score_log_file_handle.write(f"Candidate: {cluster_name}, Score: {cluster_score:.4f}\n")
                if cluster_score > best_score_overall:
                    best_score_overall = cluster_score
                    best_structure_overall = relaxed_cluster.copy()
                    best_name_overall = cluster_name
                    log(f"  ** New overall best structure found (Cluster): {best_name_overall} (Score: {best_score_overall:.4f}) **", "INFO", file_handle=score_log_file_handle)
            except Exception as e:
                log(f"Failed to build cluster directly: {e}", level="ERROR", file_handle=score_log_file_handle)

        # --- ステップ3: 最終構造選択と出力 ---
        log("Step 3: Finalizing candidate structure(s)...", "INFO", file_handle=score_log_file_handle)

        if best_structure_overall is None:
            log("No suitable surrogate structure could be generated from templates or cluster building.", level="ERROR", file_handle=score_log_file_handle)
            # finallyブロックで閉じるのでここではエラー終了しない
        else:
            best_overall_elements = set(best_structure_overall.get_chemical_symbols())
            final_structures_to_save = []

            if required_elements.issubset(best_overall_elements):
                log(f"Best structure '{best_name_overall}' (Score: {best_score_overall:.4f}) contains all required elements: {required_elements}.", "INFO", file_handle=score_log_file_handle)
                final_structures_to_save.append((best_structure_overall, best_name_overall, "overall_best"))
            else:
                log(f"Overall best structure '{best_name_overall}' (Score: {best_score_overall:.4f}) does NOT contain all required elements {required_elements}. Found {best_overall_elements}.", "WARN", file_handle=score_log_file_handle)
                log("Activating fallback: Searching/Building best structure for each required PAIR.", "WARN", file_handle=score_log_file_handle)
                required_pairs = set()
                for motif in target_motifs.get("target_distances", []):
                    pair_tuple = tuple(sorted(motif["pair"].split('-')))
                    if len(pair_tuple) == 2: required_pairs.add(pair_tuple)
                for motif in target_motifs.get("target_angles", []):
                    elements = motif["triplet"].replace('(','').replace(')','').split('-')
                    center = elements[-1]; neighbors = elements[:-1]
                    if len(neighbors) == 2:
                        required_pairs.add(tuple(sorted([center, neighbors[0]])))
                        required_pairs.add(tuple(sorted([center, neighbors[1]])))
                        required_pairs.add(tuple(sorted([neighbors[0], neighbors[1]])))
                log(f"Required pairs identified from motifs: {required_pairs}", "INFO", file_handle=score_log_file_handle)

                for pair in required_pairs:
                    pair_elements = set(pair)
                    log(f"  Searching/Building best structure for pair: {pair[0]}-{pair[1]}...", "INFO", file_handle=score_log_file_handle)
                    best_structure_for_pair, best_score_for_pair, best_name_for_pair = None, -np.inf, ""
                    log(f"    Re-scoring templates containing {pair_elements}...", "DEBUG", file_handle=score_log_file_handle)
                    pair_scored_candidates_template = 0
                    # テンプレート生成とスコアリングを再実行
                    for generator_func in candidate_generators:
                         generator_name_inner = generator_func.__name__.replace('generate_', '').replace('_candidates', '')
                         try:
                             pbar_desc_pair = f"Re-scoring {generator_name_inner} for {pair[0]}-{pair[1]}"
                             for atoms_inner, name_inner in tqdm(generator_func, desc=pbar_desc_pair, leave=False):
                                 structure_elements_inner = set(atoms_inner.get_chemical_symbols())
                                 if pair_elements.issubset(structure_elements_inner):
                                     relaxed_atoms_inner = atoms_inner.copy()
                                     try:
                                         relaxed_atoms_inner.calc = LennardJones()
                                         uf_inner = ExpCellFilter(relaxed_atoms_inner)
                                         opt_inner = BFGS(uf_inner, logfile=None)
                                         opt_inner.run(fmax=1.0, steps=15)
                                     except Exception as e_relax_inner:
                                         relaxed_atoms_inner = atoms_inner
                                     score_inner = score_structure(relaxed_atoms_inner, target_motifs, name_inner, file_handle=score_log_file_handle, relevant_elements=pair_elements)
                                     pair_scored_candidates_template += 1
                                     if score_inner > best_score_for_pair:
                                         best_score_for_pair = score_inner
                                         best_structure_for_pair = relaxed_atoms_inner.copy()
                                         best_name_for_pair = name_inner
                                         log(f"      New best template for pair {pair[0]}-{pair[1]}: {best_name_for_pair} (Pair-Specific Score: {best_score_for_pair:.4f})", "DEBUG", file_handle=score_log_file_handle)
                         except Exception as gen_e2:
                             log(f"Error during template re-scoring ({generator_name_inner}) for pair {pair}: {gen_e2}", "ERROR", file_handle=score_log_file_handle)
                    log(f"    Scored {pair_scored_candidates_template} templates containing pair {pair[0]}-{pair[1]}.", "DEBUG", file_handle=score_log_file_handle)

                    pair_motifs = [m for m in all_motifs if set(m.get("pair", m.get("triplet", "")).replace('(','').replace(')','').split('-')).issubset(pair_elements)]
                    pair_motifs.sort(key=lambda x: x.get("score", 0), reverse=True)
                    log(f"    Found {len(pair_motifs)} motifs relevant to pair {pair[0]}-{pair[1]}. Top motif score: {pair_motifs[0]['score']:.4f}" if pair_motifs else f"    No motifs found for pair {pair[0]}-{pair[1]}.", "DEBUG", file_handle=score_log_file_handle)

                    if pair_motifs:
                        try:
                            cluster_structure_pair, cluster_name_pair_base = build_cluster_from_motifs(pair_motifs[:5], max_atoms=20)
                            cluster_name_pair = f"cluster_{pair[0]}-{pair[1]}_{cluster_name_pair_base}"
                            relaxed_cluster_pair = cluster_structure_pair.copy()
                            try:
                                relaxed_cluster_pair.calc = LennardJones()
                                opt_pair = BFGS(relaxed_cluster_pair, logfile=None)
                                opt_pair.run(fmax=1.0, steps=15)
                            except Exception as e_relax_pair:
                                 log(f"Pre-relaxation failed for pair cluster {cluster_name_pair}: {e_relax_pair}", level="WARN", file_handle=score_log_file_handle)
                                 relaxed_cluster_pair = cluster_structure_pair
                            cluster_score_pair = score_structure(relaxed_cluster_pair, target_motifs, cluster_name_pair, file_handle=score_log_file_handle, relevant_elements=pair_elements)
                            log(f"    Built cluster for pair {pair[0]}-{pair[1]}: '{cluster_name_pair}', Pair-Specific Score: {cluster_score_pair:.4f}", "DEBUG", file_handle=score_log_file_handle)
                            if cluster_score_pair > best_score_for_pair:
                                best_score_for_pair = cluster_score_pair
                                best_structure_for_pair = relaxed_cluster_pair.copy()
                                best_name_for_pair = cluster_name_pair
                                log(f"      Cluster is the new best for pair {pair[0]}-{pair[1]}.", "DEBUG", file_handle=score_log_file_handle)
                        except Exception as e_cluster_pair:
                            log(f"Failed to build cluster for pair {pair}: {e_cluster_pair}", level="ERROR", file_handle=score_log_file_handle)

                    if best_structure_for_pair is not None:
                        log(f"  Selected best for pair {pair[0]}-{pair[1]}: '{best_name_for_pair}' (Pair-Specific Score: {best_score_for_pair:.4f})", "INFO", file_handle=score_log_file_handle)
                        safe_best_name = "".join(c if c.isalnum() or c in ['-', '_'] else '_' for c in best_name_for_pair)[:50]
                        final_structures_to_save.append((best_structure_for_pair, f"{pair[0]}-{pair[1]}_{safe_best_name}", f"best_for_pair_{pair[0]}-{pair[1]}"))
                    else:
                        log(f"  Could not find or build a suitable structure for pair: {pair[0]}-{pair[1]}", "WARN", file_handle=score_log_file_handle)

            # --- 最終的なファイル出力 ---
            if not final_structures_to_save:
                 log("No final structures selected for saving.", level="ERROR", file_handle=score_log_file_handle)
            else:
                log(f"Attempting to save {len(final_structures_to_save)} final structure(s)...", "INFO", file_handle=score_log_file_handle)
                for final_atoms, final_name, reason in final_structures_to_save:
                    output_poscar_path = output_dir / f"best_surrogate_{final_name}.poscar"
                    try:
                        all_dists = final_atoms.get_all_distances(mic=True); symbols = final_atoms.get_chemical_symbols(); too_close = False
                        for i, j in combinations(range(len(final_atoms)), 2):
                            min_allowed_dist = (covalent_radii[atomic_numbers[symbols[i]]] + covalent_radii[atomic_numbers[symbols[j]]]) * 0.80
                            if all_dists[i, j] < min_allowed_dist:
                                warn_msg = f"Warning: Atoms {i}({symbols[i]})-{j}({symbols[j]}) are very close ({all_dists[i, j]:.3f} Å, threshold={min_allowed_dist:.3f}Å) in the final structure '{final_name}'. DFT relaxation might fail or require careful setup."
                                log(warn_msg, level="WARN", file_handle=score_log_file_handle); too_close = True
                        write(output_poscar_path, final_atoms, format='vasp', vasp5=True, sort=True)
                        log(f"Saved best surrogate structure ({reason}) to: {output_poscar_path}", file_handle=score_log_file_handle)
                        print(f"\n>>>> Next Action: Please perform DFT relaxation (e.g., ISIF=2) on:\n{output_poscar_path.resolve()}\n")
                        if score_log_file_handle:
                             score_log_file_handle.write(f"\n>>>> Next Action: Please perform DFT relaxation (e.g., ISIF=2) on:\n{output_poscar_path.resolve()}\n")
                        if too_close:
                             warn_msg = ">>>> Warning: The generated structure contains atoms that are very close. Consider adjusting relaxation parameters (e.g., smaller POTIM) or manually inspecting the structure before running DFT.\n"
                             print(warn_msg)
                             if score_log_file_handle: score_log_file_handle.write(warn_msg)
                        saved_files_count += 1
                    except Exception as e:
                        log(f"Error saving POSCAR file for '{final_name}': {e}", level="ERROR", file_handle=score_log_file_handle)

    except (IOError, FileNotFoundError, ValueError) as e:
        log(f"An error occurred during setup or processing: {e}", level="ERROR")
    except Exception as e:
        log(f"An unexpected error occurred: {e}", level="ERROR", file_handle=score_log_file_handle)
    finally:
        if score_log_file_handle and not score_log_file_handle.closed:
            try:
                score_log_file_handle.close()
                log(f"Score log saved to {score_log_path}")
            except Exception as e_close:
                 log(f"Error closing log file {score_log_path}: {e_close}", level="ERROR")

    if saved_files_count == 0:
         log("No POSCAR files were saved successfully.", level="ERROR")
         sys.exit(1)

if __name__ == '__main__':
    main()