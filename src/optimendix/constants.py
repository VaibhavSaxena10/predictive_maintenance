
SEQ_LENGTH = 30          ### CHANGED: longer window for more context
BATCH_SIZE = 32
EPOCHS = 40
RANDOM_STATE = 42
DATASETS = ["FD001", "FD002", "FD003", "FD004"]

# advanced preprocessing config
MAX_RUL = 125            ### CHANGED: RUL capping
WINDOW_STEP = 1          ### CHANGED: step between windows
### CHANGED: fix sensor list to match 21-sensor C-MAPSS format
IMPORTANT_SENSORS = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]
SELECTED_SENSOR_COLS = [f"sensor_{i}" for i in IMPORTANT_SENSORS]  ### CHANGED
N_SENSORS = 14

USE_REGIME_SCALING = True    ### CHANGED: regime-wise normalization for FD002/FD004
USE_SMOOTHING = False        ### CHANGED: optional moving-average smoothing
SMOOTHING_WINDOW = 3         ### CHANGED

MODEL_DIR = "saved_models"
RESULTS_DIR = "results"
