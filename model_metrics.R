# =============================================================================
# CDTM Model Evaluation Script
# =============================================================================
# This script calculates topic quality metrics for trained CDTM models.
# It supports evaluation of CDTM and comparison models using various metrics:
# - Jensen-Shannon Divergence (topic distinctiveness)
# - UMass Coherence (topic interpretability) 
# - Pointwise Mutual Information (alternative coherence measure)
# =============================================================================

# Import the necessary packages
library(stringr)
library(lda)
library(NLP)
library(tm)
library(readxl)
library(Matrix)
library(Rcpp)
library(numDeriv)
library(Rcgmin)
library(optparse)
source("CDTMfunctions.R")

# accept parameters
option_list <- list(
  make_option("--each_topic", type="integer", default = 0),
  make_option("--K", type="integer", default=8, help="Number of topics."),
  make_option("--M", type="integer", default=10, help="Number of top words."),
  make_option("--M_RDJ", type="integer", default=200, help="Number of top words."),
  make_option("--max_iter", type="integer", default=10, help="Iteration times."),
  make_option("--lower_thresh", type="integer", default=50, help="Number of top words."),
  make_option("--model_type", type="character", default="CDTM"),
  make_option("--obs_variance", type="double", default=0.001),
  make_option("--chain_variance", type="double", default=0.001)
)

# Parse the command line arguments
opt_parser <- OptionParser(option_list=option_list)
opt <- parse_args(opt_parser)

# Step 1: read the data in
# Load cut abstract, see _stemBeforeWDM.R for details
data1 <- read.csv("data_cut_journal.csv")
data2 <- read.csv("data_cut_conf_filtered_by_bert.csv")
data <- rbind(data1, data2)
A <- str_count(data$author, "and")
B <- str_count(data$author, ";")

data$N_author <- 1+A+B

# Step 2: Pre-process the data
source("CDTMpreprocess.R")
lower.thresh <- opt$lower_thresh
covariates_name <- c("source", "N_author")
data$Time_slices <- data$year-1980
time_slices <- "Time_slices"
# change the data into digital numbers, refer to function data_preprocess() for details
out <- data_preprocess(data=data,
                       covariates_name=covariates_name,
                       text_name="abstract", 
                       time_slices=time_slices,
                       split_by="\\|", 
                       word.lower.thresh=lower.thresh)

K <- opt$K
M <- opt$M
M_RDJ <- opt$M_RDJ
iter <- opt$max_iter
model_type <- opt$model_type
lower_thresh <- opt$lower_thresh
obs_variance <- opt$obs_variance
chain_variance <- opt$chain_variance

model_cdtm <- readRDS(paste0("results/model_K", K, "_obs_", obs_variance,"_chain_", chain_variance, "_iter_", iter, "_thresh_", lower_thresh, "_model_", model_type, ".rds"))
Ts <- length(model_cdtm$beta$beta_byT)
source("CDTMmetrics.R")
each_topic <- opt$each_topic
if (each_topic==0) {
  print(get_JS(model_cdtm, M=M_RDJ)/Ts)
  print(coherence_score(model=model_cdtm, K=K, M=M, out=out)/K/Ts)
  print(get_PMI(model=model_cdtm, K=K, M=M, out=out)/K/Ts)
}else{
  print(coherence_score(model=model_cdtm, M=M, out=out, each_topic=each_topic)/Ts)
  print(get_PMI(model = model_cdtm, M=M, out=out, each_topic=each_topic)/Ts)
}