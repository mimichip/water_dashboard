"""Settings for the training script."""

# Set DEMAND_IS_REAL = True ONLY when demand_mld and production_mld in data/master_dataset.csv
# hold real AKSB monthly data, then re-run `python src/train.py`.
#   False: the hybrid pair comes from src/select_hybrid.py (real yearly OpenDOSM consumption)
#   True : the hybrid pair is chosen by cross-validation on the real monthly training data
DEMAND_IS_REAL = False
