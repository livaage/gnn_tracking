import uproot 
import awkward as ak
import pandas as pd
import torch 

file_path = "/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/glst/root_file/LSTrkIdxRelVal_PU200RelVal_NEVT-1__LSTNtuple.root"
# Step 1: Open the original ROOT file

LS_VARS = ["LS_pt", "LS_eta", "LS_phi"]
MD_VARS = ["MD_0_x", "MD_0_y", "MD_0_z", "MD_0_r", "MD_dphichange", "MD_1_x", "MD_1_y", "MD_1_z", "MD_1_r", "MD_dphichange"]
MD_INDEX = ["LS_MD_idx0", "LS_MD_idx1"]
TARGET = ["LS_TCidx"]
ALL_COLUMNS = LS_VARS + MD_VARS + MD_INDEX + TARGET


with uproot.open(file_path) as f:
    tree = f["tree"]
    event_data = tree.arrays(entry_start=0, entry_stop=1)

cols = tree.keys() 
sim_cols = [col for col in cols if col.startswith("sim")]
tc_cols = [col for col in cols if col.startswith("tc")]
ls_cols = [col for col in cols if col.startswith("LS")] 
md_cols = [col for col in cols if col.startswith("MD")]


ls_features = ak.to_dataframe(event_data[ls_cols])
md_cols = ak.to_dataframe(event_data[md_cols])
sim_cols = ak.to_dataframe(event_data[sim_cols])
track_info = ak.to_dataframe(event_data[tc_cols])
ls_features.to_csv('ls_features.csv')
md_cols.to_csv('md_cols.csv')
sim_cols.to_csv('sim_cols.csv')
track_info.to_csv('track_info.csv')


data = torch.load('/scratch/gpfs/IOJALVO/gnn-tracking/object_condensation/glst/md_graphs/part_0/lst_data_0_s0.pt')
print(torch.isnan(data.edge_index).any())