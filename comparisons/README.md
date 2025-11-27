# Comparison Methods

This directory contains implementations of competing topic modeling methods for comparison with CDTM.

## Available Methods

### 1. BERTopic (Python)
- **File**: `BERTopic.py`
- **Installation**: `pip install bertopic>=0.15.0`
- **Description**: Neural topic modeling using BERT embeddings
- **Usage**: `python BERTopic.py --min_topic_size=20 --nr_topics=8`

### 2. FASTopic (Python)
- **File**: `FASTopic.py`
- **Installation**: `pip install fastopic>=0.1.0`
- **Description**: Fast neural topic modeling
- **Usage**: `python FASTopic.py`

### 3. Dynamic Embedded Topic Model (DETM) (Python)
- **File**: `DETM.py`
- **Installation**: Requires manual download
  1. Download from: https://github.com/adjidieng/DETM
  2. Extract to `comparisons/DETM/` folder
  3. Install dependencies: `pip install torch scipy nltk scikit-learn`
- **Description**: Dynamic topic modeling with embeddings
- **Usage**: `python DETM.py`

### 4. ProdLDA (Python)
- **File**: `ProdLDA.py`
- **Installation**: Requires manual download
  1. Download from: https://github.com/akashgit/autoencoding_vi_for_topic_models
  2. Extract to `comparisons/autoencoding_vi_for_topic_models/` folder
  3. Install dependencies: `pip install torch torchvision torchaudio gensim`
- **Description**: Neural variational topic modeling
- **Usage**: `python ProdLDA.py`

### 5. Dynamic Linear Topic Model (DLTM) (R)
- **File**: `DLTM.R`
- **Installation**: Requires manual download
  1. Download from: https://github.com/G-Lynn/DLTM
  2. Extract to `comparisons/DLTM-master/` folder
- **Description**: Dynamic topic modeling with linear dynamics
- **Usage**: `Rscript DLTM.R`

### 6. Structural Topic Model (STM) (R)
- **File**: `STM.R`
- **Installation**: `install.packages("stm")`
- **Description**: Topic modeling with metadata integration
- **Usage**: `Rscript STM.R`

## Setup Notes

- **Pip-installable**: BERTopic, FASTopic
- **Manual download required**: DETM, ProdLDA, DLTM
- **CRAN package**: STM

All comparison scripts use the same data preprocessing pipeline as CDTM for fair comparison.
