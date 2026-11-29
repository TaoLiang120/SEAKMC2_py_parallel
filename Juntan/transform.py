from mylammps.inputs.data import lmpData
import numpy as np
ffield = ["Fe", "P"]
fname = "re.data"
data = lmpData.from_file(fname, atom_style="molecular")
data.scale_data(2.855312/3.232)
data.atoms['type'] = np.ones(len(data.atoms), dtype=int)
data.reset_atom_ids()
data.assert_force_field(ffield)
data.to_file('modified.data')