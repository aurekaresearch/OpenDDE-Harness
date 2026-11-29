"""One structure reader: Biotite AtomArray, author IDs, first model, highest occupancy.

Hydrogens are retained, never generated. Consumers select heavy atoms explicitly.
Only canonical protein residues enter the current protein-interface workflow.
"""

from pathlib import Path

import biotite
import biotite.structure as struc
import numpy as np
from biotite.structure.io import pdb, pdbx

STRUCTURE_READER = {
    "library": "biotite",
    "version": biotite.__version__,
    "policy": "canonical-protein-author-first-model-occupancy-v1",
    "hydrogens": "retain_input_only",
}


def read_protein_structure(path: str | Path) -> struc.AtomArray:
    """Read protein atoms without modifying the source or renumbering residues.

    mmCIF requires author chain/residue identifiers; missing identity is an error,
    not an implicit switch to label numbering. No parser fallback is used.
    """
    path = Path(path).expanduser().resolve(strict=True)
    try:
        if path.suffix.lower() in {".cif", ".mmcif"}:
            file = pdbx.CIFFile.read(path)
            site = file.block["atom_site"]
            for field in ("auth_asym_id", "auth_seq_id"):
                values = site[field].as_array(str)
                if np.any(np.isin(values, ["", ".", "?"])):
                    raise ValueError(f"Missing author identity: {field}")
            atoms = pdbx.get_structure(file, model=1, altloc="occupancy", use_author_fields=True)
        elif path.suffix.lower() in {".pdb", ".ent"}:
            atoms = pdb.get_structure(pdb.PDBFile.read(path), model=1, altloc="occupancy")
        else:
            raise ValueError(f"Unsupported structure format: {path.suffix}")
    except (biotite.InvalidFileError, ValueError, KeyError, IndexError) as exc:
        raise ValueError(f"Invalid protein structure {path.name}: {exc}") from exc
    atoms = atoms[struc.filter_canonical_amino_acids(atoms)]
    if not len(atoms):
        raise ValueError(f"No canonical protein atoms in {path.name}")
    if not np.all(np.isfinite(atoms.coord)):
        raise ValueError("Protein coordinates must be finite")
    if np.any(atoms.chain_id == ""):
        raise ValueError("Protein atoms require explicit chain IDs")
    keys = list(zip(atoms.chain_id, atoms.res_id, atoms.ins_code, atoms.atom_name))
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate protein atom identities after altloc selection")
    return atoms
