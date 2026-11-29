import numpy as np

from pfold.data.pdb import load_ca


def line(i, name, alt, chain, x, y, z, rec="ATOM  "):
    return (
        f"{rec}{i:5d} {name:^4s}{alt}ALA {chain}{i:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
    )


def test_load_ca(tmp_path):
    rows = [
        line(1, "N", " ", "A", 0.0, 0.0, 0.0),
        line(2, "CA", " ", "A", 1.0, 2.0, 3.0),
        line(3, "CA", "A", "A", 4.0, 5.0, 6.0),
        line(4, "CA", "B", "A", 9.0, 9.0, 9.0),
        line(5, "CA", " ", "B", 7.0, 7.0, 7.0),
        line(6, "CA", " ", "A", 1.0, 1.0, 1.0, rec="HETATM"),
        "ENDMDL",
        line(7, "CA", " ", "A", 8.0, 8.0, 8.0),
    ]
    p = tmp_path / "t.pdb"
    p.write_text("\n".join(rows) + "\n")
    X = load_ca(p)
    assert np.allclose(X, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
