# Covariate-Assisted Dynamic Topic Model (CDTM)

This repository contains the data and code for the paper *Emerging Knowledge Trend in Statistical Research: A Content-Based Analysis Using Covariate-Assisted Dynamic Topic Model*.

## Quick Start

### 1. Install Dependencies

See the [Installation & Requirements](#installation--requirements) section below for detailed setup instructions.

### 2. Run CDTM Model

```bash
# Basic CDTM training
Rscript model.R --K=8 --max_iter=5 --lower_thresh=100
```

### 3. Evaluate Results

```bash
# Calculate topic quality metrics
Rscript model_metrics.R --K=8 --M=10 --model_type=CDTM
```

## Installation & Requirements

### R Packages

Install the following R packages:

```r
# Install from CRAN
install.packages(c("Matrix", "Rcpp", "numDeriv", "optparse", "BayesLogit", "stm"))

# Rcgmin is no longer available on CRAN. Install it from the archive
# https://cran.r-project.org/src/contrib/Archive/Rcgmin/
install.packages("https://cran.r-project.org/src/contrib/Archive/Rcgmin/Rcgmin_2013-02.20.tar.gz", repos = NULL, type = "source")
```

### Python Packages

Install the following Python packages:

```bash
pip install numpy scipy scikit-learn pandas matplotlib seaborn torch transformers sentence-transformers umap-learn hdbscan
```

#### Topic Modeling Packages

For BERTopic (used in `comparisons/BERTopic.py`):
```bash
pip install bertopic>=0.15.0
```

For FASTopic (used in `comparisons/FASTopic.py`):
```bash
pip install fastopic>=0.1.0
```

For ProdLDA (used in `comparisons/ProdLDA.py`):
```bash
pip install torch torchvision torchaudio
pip install gensim
```

### System Requirements

- R version 4.0.0 or higher
- Python 3.7 or higher
- Sufficient memory for large document collections

## Data Sources

The analysis uses two primary data sources:

### 1. Journal Data (Web of Science)
- **Source**: [Web of Science database](https://www.webofscience.com/wos/alldb/basic-search)
- **Content**: Abstracts from 4 statistical journals (AOS, BKA, JASA, JRSSB)
- **Timespan**: Multiple years with metadata including publication year, authors, and source journal
- **File**: `data_cut_journal.csv`

### 2. Conference Data (PMLR)
- **Source**: [Proceedings of Machine Learning Research](https://proceedings.mlr.press)
- **Content**: Conference abstracts from machine learning venues
- **Filtering**: Only statistics-related papers (30% threshold using BERT classification)
- **File**: `data_cut_conf_filtered_by_bert.csv`

## Project Structure

```
CDTM/
├── README.md                    # This file
├── LICENSE                      # MIT License
├── model.R                      # Main CDTM execution script
├── model_metrics.R              # Topic evaluation metrics
├── data_cut_journal.csv         # Journal abstracts data
├── data_cut_conf_filtered_by_bert.csv  # Conference abstracts data
├── data_raw.csv                 # Raw data file
│
├── Core CDTM Implementation/
│   ├── CDTMpreprocess.R         # Data preprocessing functions
│   ├── CDTMmodel_init.R         # Model initialization
│   ├── CDTMtrain.R              # Main training function
│   ├── CDTMestep.R              # E-step implementation
│   ├── CDTMmu.R                 # Mean parameter optimization
│   ├── CDTMsigma.R              # Variance parameter optimization
│   ├── CDTMbeta_var.R           # Beta parameter updates
│   ├── CDTMoptbeta.R            # Beta parameter optimization
│   ├── CDTMoptbetaFuns.R        # Beta optimization helper functions
│   ├── CDTMconvergence.R        # Convergence checking
│   ├── CDTMfunctions.R          # Utility functions
│   ├── CDTMmetrics.R            # Evaluation metrics
│   ├── CDTMRcppExports.R        # Rcpp exports
│   └── src/                     # C++ source code
│       ├── CDTMCfuns.cpp        # Core C++ functions
│       ├── init.c               # C initialization
│       ├── Makevars             # Make configuration
│       ├── Makevars.win         # Windows Make configuration
│       └── RcppExports.cpp      # Rcpp exports
│
├── comparisons/                 # Competing methods implementations
│   ├── README.md                # Setup instructions for comparison methods
│   ├── BERTopic.py              # BERTopic implementation (pip package)
│   ├── FASTopic.py              # FASTopic implementation (pip package)
│   ├── ProdLDA.py               # ProdLDA implementation (requires download)
│   ├── DETM.py                  # Dynamic Embedded Topic Model (requires download)
│   ├── DLTM.R                   # Dynamic Linear Topic Model (requires download)
│   └── STM.R                    # Structural Topic Model (CRAN package)
│
├── pre_analysis.Rmd             # Exploratory data analysis (R Markdown)
├── post_analysis.Rmd            # Post-modeling analysis (R Markdown)
├── pre_analysis/                # Exploratory data analysis scripts
│   ├── publication_counts.py    # Publication trend analysis
│   ├── publication_impact_factor_trends.py  # Impact factor analysis
│   ├── HighFreqWords.txt        # High frequency words list
│   ├── publication_counts.csv   # Publication count data
│   └── publication_impact_factor_trends.csv  # Impact factor data
│
├── results/                     # Model outputs and results
│   └── .gitkeep                 # Directory placeholder
└── plots/                       # Visualization outputs
    └── .gitkeep                 # Directory placeholder
```

## Usage Guide

### Data Preprocessing

The CDTM workflow begins with data preprocessing to convert raw text into the required format:

```r
# Load and combine datasets
data1 <- read.csv("data_cut_journal.csv")
data2 <- read.csv("data_cut_conf_filtered_by_bert.csv")
data <- rbind(data1, data2)

# Calculate author count as covariate
data$N_author <- 1 + str_count(data$author, "and") + str_count(data$author, ";")

# Preprocess text data
source("CDTMpreprocess.R")
out <- data_preprocess(data=data,
                       covariates_name=c("source", "N_author"),
                       text_name="abstract",
                       time_slices="Time_slices",
                       split_by="\\|",
                       word.lower.thresh=30)
```

### Running CDTM

The main training script supports various parameters:

```bash
# Basic usage
Rscript model.R

# Custom parameters
Rscript model.R --K=10 --max_iter=10 --lower_thresh=50 --obs_variance=0.01 --chain_variance=0.01

# DTM variant (without covariates)
Rscript model.R --model=DTM --K=8 --max_iter=5
```

**Key Parameters:**
- `--K`: Number of topics (default: 8)
- `--max_iter`: Maximum EM iterations (default: 5)
- `--lower_thresh`: Minimum word frequency threshold (default: 30)
- `--obs_variance`: Observation variance parameter (default: 0.005)
- `--chain_variance`: Chain variance for temporal dynamics (default: 0.005)
- `--model`: Model type - "CDTM" or "DTM" (default: "CDTM")

### Running Comparison Models

**Note**: Some comparison models require downloading external dependencies. See the setup instructions in each script file.

#### BERTopic (pip package)
```bash
cd comparisons/
python BERTopic.py --min_topic_size=20 --nr_topics=8
```

#### FASTopic (pip package)
```bash
cd comparisons/
python FASTopic.py
```

#### Dynamic Embedded Topic Model (DETM) - requires download
```bash
# First download DETM from: https://github.com/adjidieng/DETM
# Extract to comparisons/DETM/ folder
cd comparisons/
python DETM.py
```

#### ProdLDA - requires download
```bash
# First download from: https://github.com/akashgit/autoencoding_vi_for_topic_models
# Extract to comparisons/autoencoding_vi_for_topic_models/ folder
cd comparisons/
python ProdLDA.py
```

#### Dynamic Linear Topic Model (DLTM) - requires download
```bash
# First download from: https://github.com/G-Lynn/DLTM
# Extract to comparisons/DLTM-master/ folder
cd comparisons/
Rscript DLTM.R
```

#### Structural Topic Model (STM) - CRAN package
```bash
cd comparisons/
Rscript STM.R
```

### Evaluation Metrics

Calculate topic quality metrics for trained models:

```bash
# Evaluate CDTM model
Rscript model_metrics.R --K=8 --M=10 --model_type=CDTM

# Evaluate specific topic
Rscript model_metrics.R --K=8 --M=10 --model_type=CDTM --each_topic=1
```

**Available Metrics:**
- **Jensen-Shannon Divergence**: Measures topic distinctiveness
- **UMass Coherence**: Measures topic interpretability
- **Pointwise Mutual Information**: Alternative coherence measure

## Implementation Details

### CDTM Workflow

The CDTM implementation follows a structured EM-based workflow where functions work together in a coordinated sequence:

1. **Data Preprocessing** (`CDTMpreprocess.R`):
   - `data_preprocess()`: Converts raw text to document-term matrices
   - Handles covariates and temporal information
   - Filters vocabulary based on frequency thresholds
   - Returns processed documents, vocabulary, and metadata

2. **Model Initialization** (`CDTMmodel_init.R`):
   - `settings_init()`: Configures model parameters and settings using preprocessed data
   - `cdtm_init()`: Initializes topic distributions and temporal dynamics
   - Sets up EM algorithm parameters and convergence criteria

3. **EM Training** (`CDTMtrain.R`):
   - `cdtm_train()`: Orchestrates the entire training process
   - **E-step**: Calls `estep()` to update topic assignments and sufficient statistics
   - **M-step**: Calls `opt.mu()`, `opt.sigma()`, and `opt.beta()` to optimize parameters
   - **Convergence**: Uses `convergence.check()` to monitor algorithm convergence
   - Iterates until convergence or maximum iterations reached

4. **Parameter Updates** (Coordinated by `cdtm_train()`):
   - **E-step** (`CDTMestep.R`): `estep()` updates topic assignments
   - **M-step**: `opt.mu()` (mean), `opt.sigma()` (variance), `opt.beta()` (beta) optimization
   - **Convergence** (`CDTMconvergence.R`): `convergence.check()` monitors progress

5. **Evaluation** (`CDTMmetrics.R`):
   - `get_JS()`, `coherence_score()`, `get_PMI()`: Calculate topic quality metrics
   - Uses trained model parameters and original documents for evaluation

### Key Functions

**Main User-Facing Functions:**
- `cdtm_train()`: Main training function implementing EM algorithm for CDTM
- `data_preprocess()`: Preprocesses raw text data into CDTM-compatible format
- `settings_init()`: Initializes model settings and configuration parameters
- `cdtm_init()`: Initializes model parameters and topic distributions

**Data Processing:**
- `asSTMCorpus()`: Converts data to STM-compatible format
- `doc.to.ijv()`: Converts documents to sparse matrix format
- `read.slam()`: Converts simple triplet matrix to list format

**Model Training (Internal):**
- `estep()`: E-step implementation for topic assignment updates
- `opt.mu()`: Mean parameter optimization
- `opt.sigma()`: Variance parameter optimization
- `opt.beta()`: Beta parameter optimization

**Evaluation:**
- `get_JS()`: Calculate Jensen-Shannon divergence between topics
- `coherence_score()`: Calculate UMass coherence score
- `get_PMI()`: Calculate Pointwise Mutual Information coherence


## Citation & License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
