settings_init <- function(out, K, prevalence=NULL, max.em.its=25, obs_variance=0.5, chain_variance=0.05, 
                          verbose=0, seed=1, mod="CDTM"){
  #' Initialize settings for CDTM model
  #' 
  #' @param out list output from data_preprocess() containing documents, vocab, and metadata
  #' @param K integer number of topics
  #' @param prevalence formula for prevalence covariates (e.g., ~ source + N_author)
  #' @param max.em.its integer maximum number of EM iterations (default: 25)
  #' @param obs_variance numeric observation variance parameter (default: 0.5)
  #' @param chain_variance numeric chain variance parameter for temporal dynamics (default: 0.05)
  #' @param verbose integer verbosity level (default: 0)
  #' @param seed integer random seed for reproducibility (default: 1)
  #' @param mod character model type, either "CDTM" or "DTM" (default: "CDTM")
  #' @return list containing model settings and initialization parameters
  documents <- out$documents
  vocab <- out$vocab
  
  # dynamic model initialization
  time_slices <- out$meta$Time_slices-min(out$meta$Time_slices)
  num_time_slices <- length(unique(time_slices))
  data <- out$meta
  
  # Convergence tolerance. EM stops when relative change is below this level
  emtol <- 1e-5
  sigma.prior <- 0
  
  # turn to stm format as suggested in package stm
  args <- asSTMCorpus(documents, vocab, data)
  documents <- args$documents
  vocab <- args$vocab
  data <- args$data
  
  # length of Documents
  N <- length(documents)
  # to make it a vector: organize by document/word
  wcountvec <- unlist(lapply(documents, function(x) rep(x[1,], times=x[2,])),use.names=FALSE)
  wcounts <- list(Group.1=sort(unique(wcountvec)))
  wcounts$x <- tabulate(wcountvec)
  rm(wcountvec)
  # number of words
  V <- length(wcounts$Group.1)
  Ts <- length(unique(out$meta$Time_slices))
  if (mod=="CDTM" & !is.null(prevalence)){
    # deal with the prevalence covariate matrix
    termobj <- terms(prevalence, data = data)
    xmat <- sparse.model.matrix(termobj,data=data)
    xmat <- as.matrix(xmat)
    # to initialize all the settings
    covariates <- list(X=xmat, formula=prevalence)
  }else{
    covariates <- NULL
  }
  settings <- list(dim=list(K=K, V=V, N=N, Ts=Ts, wcounts=wcounts),
                   convergence=list(max.em.its=max.em.its, em.converge.thresh=emtol, 
                                    allow.neg.change=TRUE),
                   covariates=covariates,
                   gamma=list(maxits = 1000, mod=mod),
                   sigma=list(prior=sigma.prior),
                   init=list(alpha=(50/K), eta=.01, recoverEG=TRUE), 
                   beta=list(time_slices=time_slices, num_time_slices=num_time_slices,
                             obs_variance=obs_variance, chain_variance=chain_variance),
                   seed=seed,
                   verbose=verbose)
  return(settings)
}


cdtm_init <- function(documents, settings) {
  #' Initialize CDTM model parameters
  #' 
  #' @param documents list of processed documents from data_preprocess()
  #' @param settings list of model settings from settings_init()
  #' @return list containing initialized model parameters (mu, sigma, beta, lambda, etc.)
  K <- settings$dim$K
  V <- settings$dim$V
  N <- settings$dim$N
  Ts <- settings$dim$Ts
  alpha <- settings$init$alpha 
  eta <- settings$init$eta 
  verbose <- settings$verbose
  # Prepare the Gram matrix
  docs <- doc.to.ijv(documents)
  mat <- Matrix::sparseMatrix(docs$i,docs$j, x=docs$v)
  rm(docs)
  wprob <- Matrix::colSums(mat)
  wprob <- wprob/sum(wprob)
  keep <- NULL
  # initialize all the beta
  Q <- gram(mat)
  Qsums <- rowSums(Q)
  if(any(Qsums==0)) {
    # if there are zeroes, we want to remove them for just the anchor word procedure.
    temp.remove <- which(Qsums==0)
    if(is.null(keep)) {
      keep <- which(Qsums!=0)
    } else {
      keep <- keep[which(Qsums!=0)]
    }
    Q <- Q[-temp.remove,-temp.remove]
    Qsums <- Qsums[-temp.remove]
    wprob <- wprob[-temp.remove]
  }
  Q <- Q/Qsums
  anchor <- fastAnchor(Q, K=K, verbose=verbose)
  beta <- recoverL2(Q, anchor, wprob, verbose=verbose, recoverEG=settings$init$recoverEG)$A
  
  if(settings$gamma$mod == "DTM"){
    #Different Modes
    resetdocs <- lapply(documents, function(x) {
      x[1, ] <- as.integer(x[1, ] - 1)
      x})
    mod <- lda::lda.collapsed.gibbs.sampler(resetdocs, K, 1:V, num.iterations = 100,
                                            alpha=alpha, eta=eta)
    
    beta <- as.numeric(mod$topics) + eta #recasting to avoid overflow
    beta <- matrix(beta, nrow=K)
    beta <- beta/rowSums(beta)
    
    theta <- as.numeric(mod$document_expects) #these are actually sums not expects
    theta[theta==0] <- .01 #stabilize the 0's for the log case
    theta <- matrix(theta, nrow=K) #reorganize
    Ndoc <- colSums(theta) #get word counts by doc
    theta <- t(theta)/Ndoc  #norm to proportions
    lambda <- log(theta) - log(theta[,K]) #get the log-space version
    lambda <- lambda[,-K, drop=FALSE] #drop off the last column
    rm(theta) #clear out theta
    mu <- colMeans(lambda) #make a globally shared mean
    mu <- matrix(mu, ncol=1)
    sigma <- cov(lambda)    
  }
  
  # generate other parameters
  mu <- matrix(0, nrow=(K-1),ncol=1)
  if(settings$gamma$mod=="CDTM"){  sigma <- rep(list(diag(20, nrow=(K-1))), Ts)
  }else sigma <- diag(20, nrow=(K-1))
  lambda <- matrix(0, nrow=N, ncol=(K-1))
  # repeat beta for time_slices
  beta <- rep(list(beta), Ts)
  ## generate the variance/fwd_variance
  var <- rep(list(matrix(rep(0, (Ts+1)*V), ncol = Ts+1)), K)
  fwd_var <- rep(list(matrix(rep(0, (Ts+1)*V), ncol = Ts+1)), K)
  # generate the mean/fwd_mean
  mean <- rep(list(matrix(rep(0, (Ts+1)*V), ncol = Ts+1)), K)
  fwd_mean <- rep(list(matrix(rep(0, (Ts+1)*V), ncol = Ts+1)), K)
  ## generate zeta (variational parameter)
  zeta <- rep(list(matrix(rep(0, Ts))), K)
  
  model <- list(mu=mu, sigma=sigma, beta=beta, lambda=lambda, 
                var=list(var=var, fwd_var=fwd_var), 
                mean=list(mean=mean, fwd_mean=fwd_mean), 
                zeta=zeta)
  
  return(model)
}

