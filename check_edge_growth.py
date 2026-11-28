#!/usr/bin/env python3
"""
Quick script to check if edge count is growing during training.
Add this temporarily to your loss function to diagnose.
"""

# Add this to GraphConstructionHingeEmbeddingLoss.forward() right after line 190:

"""
# DEBUG: Print edge counts
if self.training and hasattr(self, '_step_count'):
    self._step_count = getattr(self, '_step_count', 0) + 1
    if self._step_count % 10 == 0:
        print(f"Step {self._step_count}: "
              f"att_edges={att_edges.shape[1]}, "
              f"rep_edges={rep_edges.shape[1]}")
else:
    self._step_count = 0
"""

print("""
To diagnose edge growth, add this code to your loss function
at line 190 in metric_learning.py (after att_edges, rep_edges = self._get_edges(...)):

        # DEBUG: Print edge counts
        if self.training:
            if not hasattr(self, '_step_count'):
                self._step_count = 0
            self._step_count += 1
            if self._step_count % 10 == 0:
                print(f"Step {self._step_count}: "
                      f"att_edges={att_edges.shape[1]}, "
                      f"rep_edges={rep_edges.shape[1]}")

This will show you if rep_edges is growing over time.

EXPECTED OUTPUT if this is the issue:
  Step 10: att_edges=12000, rep_edges=50000
  Step 20: att_edges=12000, rep_edges=150000  ← Growing!
  Step 30: att_edges=12000, rep_edges=300000  ← Getting worse!
  
If rep_edges keeps growing, that's your slowdown cause!

FIX: Add max_rep_edges_train: 100000 to your config
""")

