import uproot 
import awkward as ak
import numpy as np
import pandas as pd 


file_path = "/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/cms_mc/mc_rootfiles/ntuple_1.root"
# Step 1: Open the original ROOT file

f = uproot.open(file_path)
ntuple_key = f.keys()[0]
sub_keys = f[ntuple_key].keys()
hit_key = next(x for x in sub_keys if x.startswith("hits"))
cell_key = next(x for x in sub_keys if x.startswith("cell"))

hits = ak.to_dataframe(
    f[ntuple_key][hit_key].arrays(
        entry_start=0, entry_stop=1
    )
)
cells = ak.to_dataframe(
    f[ntuple_key][cell_key].arrays(
        entry_start=0, entry_stop= 1
    )
)

branches_hits = {col: hits[col].to_numpy() for col in hits.columns}
branches_cells= {col: cells[col].to_numpy() for col in cells.columns}

# Wrap each array in a list to make it one entry (1 event)
branches_hits_grouped = {
    k: ak.Array([v]) for k, v in branches_hits.items()
}
branches_cells_grouped = {
    k: ak.Array([v]) for k, v in branches_cells.items()
}

with uproot.recreate("ntuple_1.root") as f:
    ntuple_dir = f.mkdir("ntuple")
    ntuple_dir.mktree("hits", {k: v.type for k, v in branches_hits_grouped.items()})
    ntuple_dir["hits"].extend(branches_hits_grouped)

    ntuple_dir.mktree("cells", {k: v.type for k, v in branches_cells_grouped.items()})
    ntuple_dir["cells"].extend(branches_cells_grouped)

