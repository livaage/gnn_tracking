import uproot 
import awkward as ak
import numpy as np
import pandas as pd 


file_path = "/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/glst/root_file/LSTrkIdxRelVal_PU200RelVal_NEVT-1__LSTNtuple.root"
# Step 1: Open the original ROOT file

f = uproot.open(file_path)
ntuple_key = f.keys()[0]
sub_keys = f[ntuple_key].keys()
print(sub_keys)