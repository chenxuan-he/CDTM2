# =============================================================================
# Structural Topic Model (STM) Implementation for CDTM Comparison
# =============================================================================
# This script implements STM for comparison with CDTM.
# STM is a topic model that allows for the inclusion of metadata.
#
# SETUP INSTRUCTIONS:
# 1. Install the STM R package:
#    install.packages("stm")
# 2. Install additional required R packages:
#    install.packages(c("stringr","NLP","tm","readxl","Matrix","Rcpp","numDeriv","optparse"))
# 3. Install Rcgmin from archive:
#    install.packages("https://cran.r-project.org/src/contrib/Archive/Rcgmin/Rcgmin_2013-02.20.tar.gz", repos = NULL, type = "source")
#
# STM is an R package available on CRAN, so no manual download is required.
# =============================================================================

# ---- Preprocess and get the Out object ----
rm(list = ls())
library(stringr)
library(NLP)
library(tm)
library(readxl)
library(Matrix)
library(Rcpp)
library(numDeriv)
library(Rcgmin)
library(optparse)
source("../CDTMfunctions.R")

K <- 8
max_iter <- 5
lower.thresh <- 200
n_times_slices <- 45
set.seed(16)

# Step 1: read the data in
# Load cut abstract, see _stemBeforeWDM.R for details
data1 <- read.csv("../data_cut_journal.csv")
data2 <- read.csv("../data_cut_conf_filtered_by_bert.csv")
data <- rbind(data1, data2)
data$Index <- 1:nrow(data)
A <- str_count(data$author, "and")
B <- str_count(data$author, ";")

data$N_author <- 1+A+B

# Step 2: Pre-process the data
source("../CDTMpreprocess.R")
covariates_name <- c("Index", "source", "N_author")
data$Time_slices <- data$year-1980
time_slices <- "Time_slices"
# change the data into digital numbers, refer to function data_preprocess() for details
out <- data_preprocess(data=data,
                       covariates_name=covariates_name,
                       text_name="abstract", 
                       time_slices=time_slices,
                       split_by="\\|", 
                       word.lower.thresh=lower.thresh)

Ts <- max(out$meta$Time_slices)-min(out$meta$Time_slices)+1
library(stm)
init.stm <- "LDA"
it.stm <- 5
models_stm <- list()

model_stm <- stm(documents = out$documents,
                 max.em.its = it.stm, init.type = init.stm, sigma.prior = 1, gamma.prior = "L1", 
                 vocab = out$vocab, K=K, prevalence =~ source+N_author,
                 data = out$meta, verbose = F)

for (tt in 1:Ts) {
  index <- which(out$meta$Time_slices==tt-1)
  tryCatch(
    model_stm <- stm(documents = out$documents[index],
                     max.em.its = it.stm, init.type = init.stm, sigma.prior = 1, gamma.prior = "L1", 
                     vocab = out$vocab, K=K, prevalence =~ source+N_author,
                     data = out$meta[index,], verbose = F),
    error = function(ex){
      models_stm[[tt]] <- model_stm
    },
    finally = {})
  models_stm[[tt]] <- model_stm
}

source("../CDTMmetrics.R")
M <- 10
print(get_JS(models_stm, M=200, mod = "STM", out=out)/Ts)
# get out by model.R
print(coherence_score(model=models_stm, M=M, out=out, mod = "STM", K=K)/K/Ts)
print(get_PMI(model = models_stm, M=M, out=out, mod = "STM", K=K)/K/Ts)
