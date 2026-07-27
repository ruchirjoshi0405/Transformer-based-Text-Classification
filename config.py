# # config.py

# # File paths
# TRAIN_CSV = "data/train.csv"
# TEST_CSV = "data/test.csv"
# MODEL_PATH = "transformer_model.pth"

# # Model architecture
# SRC_VOCAB_SIZE = 30000
# TGT_VOCAB_SIZE = 3  # ternary classification: Positive, Negative, Neutral
# SRC_SEQ_LEN = 256
# TGT_SEQ_LEN = 2
# D_MODEL = 256
# N_LAYERS = 3
# H = 8
# D_FF = 1024
# DROPOUT = 0.3

# # Training settings
# BATCH_SIZE = 128
# EPOCHS = 10
# LEARNING_RATE = 3e-4
# DEVICE = "cuda"  # Use "cuda" if GPU is available, else "cpu"


# config.py

# # File paths
# TRAIN_CSV = "data/train.csv"
# TEST_CSV = "data/test.csv"
# MODEL_PATH = "transformer_model.pth"

# # Model architecture
# SRC_VOCAB_SIZE = 30000
# TGT_VOCAB_SIZE = 3  # ternary classification: Positive, Negative, Neutral
# SRC_SEQ_LEN = 256
# TGT_SEQ_LEN = 2
# D_MODEL = 256
# N_LAYERS = 3
# H = 8
# D_FF = 1024  # optional: reduce to 512 if needed
# DROPOUT = 0.4

# # Training settings
# BATCH_SIZE = 64
# EPOCHS = 30
# LEARNING_RATE = 2e-4
# DEVICE = "cuda"

# # Extras
# EARLY_STOPPING_PATIENCE = 3
# WEIGHTED_LOSS = True

# # File paths
# TRAIN_CSV = "data/train_balanced.csv"
# TEST_CSV = "data/test.csv"
# MODEL_PATH = "transformer_model.pth"

# # Model architecture
# SRC_VOCAB_SIZE = 30000
# TGT_VOCAB_SIZE = 3  # ternary classification: Positive, Negative, Neutral
# SRC_SEQ_LEN = 256
# TGT_SEQ_LEN = 2
# D_MODEL = 256
# N_LAYERS = 3
# H = 8
# D_FF = 1024  # optional: reduce to 512 if needed
# DROPOUT = 0.3

# # Training settings
# BATCH_SIZE = 128
# EPOCHS = 10
# LEARNING_RATE = 3e-4
# DEVICE = "cuda"

# # Extras
# EARLY_STOPPING_PATIENCE = 3
# WEIGHTED_LOSS = True


TRAIN_CSV = "data/train_balanced.csv"
TEST_CSV = "data/test.csv"
MODEL_PATH = "transformer_model.pth"

# Model architecture
SRC_VOCAB_SIZE = 36000
TGT_VOCAB_SIZE = 3  # Positive, Negative, Neutral
SRC_SEQ_LEN = 256
TGT_SEQ_LEN = 3
D_MODEL = 256
N_LAYERS = 3
H = 8
D_FF = 1024
DROPOUT = 0.3

# Training settings
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 3e-4
DEVICE = "cuda"

# Extras
EARLY_STOPPING_PATIENCE = 3
WEIGHTED_LOSS = True


