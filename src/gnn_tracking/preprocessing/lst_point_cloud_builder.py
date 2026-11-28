import awkward as ak
import numpy as np
import pandas as pd
import torch
import uproot
from torch_geometric.data import Data



class LSTPointCloudBuilder: 
    def __init__(
        self, 
        outdir: str | PurePath,
        indir: str | PurePath,
        redo: bool = True,

    )