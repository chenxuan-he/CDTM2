# =============================================================================
# CDTM Main Execution Script
# =============================================================================
# This script demonstrates the complete workflow for running the 
# Covariate-Assisted Dynamic Topic Model (CDTM). It includes:
# 1. Data loading and preprocessing
# 2. Model initialization and parameter setup
# 3. Model training using EM algorithm
# 4. Results saving and output
# =============================================================================

# Import the necessary packages
library(stringr)    # String manipulation
library(lda)        # Latent Dirichlet Allocation utilities
library(NLP)        # Natural Language Processing
library(tm)         # Text Mining
library(readxl)     # Excel file reading
library(Matrix)     # Sparse matrix operations
library(Rcpp)       # R-C++ integration
library(numDeriv)   # Numerical derivatives
library(Rcgmin)     # Conjugate gradient optimization
library(optparse)   # Command line argument parsing
source("CDTMfunctions.R")  # Core CDTM utility functions

# =============================================================================
# STEP 0: Command Line Arguments and Configuration
# =============================================================================
# Define command line options for model configuration
option_list <- list(
  make_option("--max_iter", type="integer", default=5, help="Number of iterations in EM algorithm."),
  make_option("--K", type="integer", default=8, help="Number of topics."),
  make_option("--lower_thresh", type="integer", default=30, help="Thresh for words frequency to enter the model."),
  make_option("--obs_variance", type="numeric", default=.005, help="obs_variance refers to pre-set variance $\\varsigma^2$."),
  make_option("--chain_variance", type="numeric", default=.005, help="chain_variance refers to pre-set variance $\\sigma^2$."),
  make_option("--verbose", type="logical", default=TRUE, help="Output logging or not."),
  make_option("--model", type="character", default="CDTM", help="Model: DTM or CDTM.")
)
# Parse the command line arguments
opt_parser <- OptionParser(option_list=option_list)
opt <- parse_args(opt_parser)

# =============================================================================
# STEP 1: Data Loading and Preparation
# =============================================================================
# Load the preprocessed text data from journal and conference abstracts
data1 <- read.csv("data_cut_journal.csv")  # Journal abstracts
data2 <- read.csv("data_cut_conf_filtered_by_bert.csv")     # Conference abstracts (BERT-filtered)
data <- rbind(data1, data2)                # Combine datasets

# Calculate number of authors per document as a covariate
# Count "and" and ";" to estimate author count
A <- str_count(data$author, "and")
B <- str_count(data$author, ";")
data$N_author <- 1+A+B  # Total author count per document

# =============================================================================
# STEP 2: Data Preprocessing
# =============================================================================
source("CDTMpreprocess.R")  # Load data preprocessing functions

# Set preprocessing parameters
lower.thresh <- opt$lower_thresh           # Word frequency threshold
covariates_name <- c("source", "N_author") # Covariates to include
data$Time_slices <- data$year-1980         # Convert years to time slices (starting from 1980)
time_slices <- "Time_slices"               # Time variable name

# Preprocess the data: convert text to document-term matrix format
# This function handles text tokenization, vocabulary filtering, and metadata preparation
out <- data_preprocess(data=data,
                       covariates_name=covariates_name,
                       text_name="abstract",      # Column containing text data
                       time_slices=time_slices,   # Time variable
                       split_by="\\|",            # Word separator (pipe-delimited)
                       word.lower.thresh=lower.thresh)  # Minimum word frequency

# =============================================================================
# STEP 3: Model Settings and Initialization
# =============================================================================
source("CDTMmodel_init.R")  # Load model initialization functions

# Set model parameters
K <- opt$K                    # Number of topics
obs_variance <- opt$obs_variance    # Observation variance (ς²) - controls topic-word variability
chain_variance <- opt$chain_variance # Chain variance (σ²) - controls temporal dynamics
verbose <- opt$verbose        # Verbosity level for logging

# Define covariate model for topic prevalence
# This specifies how covariates (source, N_author) affect topic proportions
prevalence =~ source+N_author

# Initialize model settings and configuration
settings <- settings_init(out, K, 
                         prevalence=prevalence,     # Covariate model
                         verbose=verbose,           # Logging level
                         max.em.its=opt$max_iter,   # Maximum EM iterations
                         obs_variance=obs_variance, # Observation variance
                         chain_variance=chain_variance, # Chain variance
                         mod=opt$model)             # Model type (CDTM/DTM)

# =============================================================================
# STEP 4: Parameter Initialization
# =============================================================================
# Initialize model parameters (topic distributions, temporal dynamics, etc.)
model <- cdtm_init(out$documents, settings)

# =============================================================================
# STEP 5: Model Training
# =============================================================================
# Load all training-related functions
source("CDTMtrain.R")        # Main training function
source("CDTMestep.R")        # E-step implementation (requires C++ compilation)
source("CDTMmu.R")           # Mean parameter optimization
source("CDTMsigma.R")        # Variance parameter optimization
source("CDTMbeta_var.R")     # Beta parameter and variance updates
source("CDTMoptbeta.R")      # Beta parameter optimization
source("CDTMconvergence.R")  # Convergence checking

# Initialize global variables for the training process
mean.global <- model$mean     # Global mean parameters
var.global <- model$var       # Global variance parameters
zeta.global <- model$zeta     # Global zeta parameters
obs.global_byT <- NULL        # Observations by time slice
obs.global_byK <- NULL        # Observations by topic

# Train the CDTM model using EM algorithm
# This is the main training function that iteratively updates all parameters
model_cdtm <- cdtm_train(documents=out$documents,
                         vocab=out$vocab, 
                         time_slices=out$meta$Time_slices, 
                         settings=settings, 
                         model=model)

# =============================================================================
# STEP 6: Save Results
# =============================================================================
# Save the trained model with descriptive filename
saveRDS(model_cdtm, file=paste0("results/model_K", K, "_obs_", obs_variance, 
                                "_chain_", chain_variance, "_iter_", opt$max_iter, 
                                "_thresh_", lower.thresh, "_model_", opt$model, ".rds"))
