from Bio.PDB import PDBParser

RNA_RESIDUES = {"A", "U", "G", "C"}

parser = PDBParser(QUIET=True)

def process_pdb_file(file_path):
    try:
        structure = parser.get_structure("RNA", file_path)
        sequence = []
        coords = []

        for model in structure:
            for chain in model:
                for residue in chain:
                    resname = residue.get_resname().strip()

                    if resname in RNA_RESIDUES:
                        sequence.append(resname)

                        if "P" in residue:
                            atom = residue["P"]
                            coords.append(atom.get_coord())

        if len(sequence) < 5:
            return None

        return {
            "sequence": "".join(sequence),
            "coords": coords
        }

    except Exception:
        return None
