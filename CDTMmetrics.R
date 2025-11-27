JS_metric <- function(words, documents, index){
  return((p_2(words, documents, index)+.001)/(p_1(words[2], documents, index)+p_1(words[1], documents, index)-p_2(words, documents, index)))
}

PMI_metric <- function(words, documents, index){
  return(log(((p_2(words, documents, index)+.001))/p_1(words[2], documents, index)/p_1(words[1], documents, index))/(-log(p_2(words, documents, index)+.001)))
}

get_JS <- function(model, M, mod="CDTM", out=NULL, K=0, Ts=0) {
  #' Calculate Jensen-Shannon divergence between topics
  #' 
  #' @param model trained topic model object
  #' @param M integer number of top words to consider for each topic
  #' @param mod character model type ("CDTM", "STM", or "DLTM")
  #' @param out list containing documents and metadata (required for STM/DLTM)
  #' @param K integer number of topics (required for STM/DLTM)
  #' @param Ts integer number of time slices (required for DLTM)
  #' @return numeric average Jensen-Shannon divergence between all topic pairs
  if (mod == "STM") {
    models_stm <- model
    if(min(out$meta$Time_slices)==0){Time_slices=out$meta$Time_slices+1
    }else Time_slices <- out$meta$Time_slices
    K <- models_stm[[1]]$settings$dim$K
    documents <- out$documents
    diver <- 0
    # compute under each topic
    Ts <- max(Time_slices)
    for (t in 1:Ts) {
      model_stm <- models_stm[[t]]
      for (k1 in 1:(K-1)) {
        for (k2 in (k1+1):K) {
          index <- which(Time_slices == t)
          words.sorted.k1 <- order(model_stm$beta$logbeta[[1]][k1,], decreasing = TRUE)[1:M]
          words.sorted.k2 <- order(model_stm$beta$logbeta[[1]][k2,], decreasing = TRUE)[1:M]
          diver <- diver + length(intersect(words.sorted.k1, words.sorted.k2))/length(union(words.sorted.k1, words.sorted.k2))
        }
      }
    }
    return(2*diver/(K*(K-1)))
  }else if (mod == "DLTM"){
    documents <- out$documents
    diver <- 0
    for (t in 1:Ts) {
      # compute under each topic
      for (k1 in 1:(K-1)) {
        for (k2 in (k1+1):K) {
          index <- which(out$meta$Time_slices == t)
          words.sorted.k1 <- order(model[[k1]][,t], decreasing = TRUE)[1:M]
          words.sorted.k2 <- order(model[[k2]][,t], decreasing = TRUE)[1:M]
          diver <- diver + length(intersect(words.sorted.k1, words.sorted.k2))/length(union(words.sorted.k1, words.sorted.k2))
        }
      }
    }
    return(2*diver/(K*(K-1)))
  }
  if(min(model$settings$beta$time_slices)==0){Time_slices=model$settings$beta$time_slices+1
  }else Time_slices <- model$settings$beta$time_slices
  Ts <- model$settings$dim$Ts
  K <- model$settings$dim$K
  D <- dim(model$theta)[1]
  documents <- out$documents
  diver <- 0
  # first we need to divide it to several time slices
  for (t in 1:Ts) {
    # compute under each topic
    for (k1 in 1:(K-1)) {
      for (k2 in (k1+1):K) {
        index <- which(Time_slices == t)
        words.sorted.k1 <- order(model$beta$beta_byT[[t]][k1,], decreasing = TRUE)[1:M]
        words.sorted.k2 <- order(model$beta$beta_byT[[t]][k2,], decreasing = TRUE)[1:M]
        diver <- diver + length(intersect(words.sorted.k1, words.sorted.k2))/length(union(words.sorted.k1, words.sorted.k2))
      }
    }
  }
  return(2*diver/(K*(K-1)))
}


get_PMI <- function(model, M, mod="CDTM", out=NULL, K=0, Ts=0, each_topic=0) {
  #' Calculate Pointwise Mutual Information coherence score
  #' 
  #' @param model trained topic model object
  #' @param M integer number of top words to consider for each topic
  #' @param mod character model type ("CDTM", "STM", or "DLTM")
  #' @param out list containing documents and metadata (required for STM/DLTM)
  #' @param K integer number of topics (required for STM/DLTM)
  #' @param Ts integer number of time slices (required for DLTM)
  #' @param each_topic integer specific topic to evaluate (0 for all topics)
  #' @return numeric average PMI coherence score
  if (each_topic==0) {
    k_index <- 1:K
  }else{k_index <- each_topic}
  if (mod == "STM") {
    models_stm <- model
    if(min(out$meta$Time_slices)==0){Time_slices=out$meta$Time_slices+1
    }else Time_slices <- out$meta$Time_slices
    K <- models_stm[[1]]$settings$dim$K
    documents <- out$documents
    coher <- 0
    # compute under each topic
    Ts <- max(Time_slices)
    for (t in 1:Ts) {
      model_stm <- models_stm[[t]]
      for (k in k_index) {
        # get the most M probable words
        words.sorted <- order(model_stm$beta$logbeta[[1]][k,], decreasing = TRUE)[1:M]
        for (i in 2:M) {
          for (j in 1:(i-1)) {
            index <- which(Time_slices == t)
            if(p_1(words.sorted[j], documents,index)==0 | p_1(words.sorted[i], documents,index)==0) next
            coher <- coher+PMI_metric(words.sorted[c(i,j)], documents, index)
          }
        }
      }
    }
    return(2*coher/(M*(M-1)))
  }else if (mod == "DLTM"){
    documents <- out$documents
    coher <- 0
    for (k in k_index) {
      # compute under each topic
      for (t in 1:Ts) {
        index <- which(out$meta$Time_slices == t)
        # get the most M probable words
        words.sorted <- order(model[[k]][,t], decreasing = TRUE)
        words.sorted <- words.sorted[sapply(words.sorted, p_1, documents, index)>0]
        for (i in 2:M) {
          for (j in 1:(i-1)) {
            # Sys.sleep(.1)
            if(p_1(words.sorted[j], documents,index)==0 | p_1(words.sorted[i], documents,index)==0) next
            coher <- coher+PMI_metric(words.sorted[c(i,j)], documents, index)
          }
        }
      }
    }
    return(2*coher/(M*(M-1)))
  }
  if(min(model$settings$beta$time_slices)==0){Time_slices=model$settings$beta$time_slices+1
  }else Time_slices <- model$settings$beta$time_slices
  Ts <- model$settings$dim$Ts
  K <- model$settings$dim$K
  D <- dim(model$theta)[1]
  documents <- out$documents
  coher <- 0
  # first we need to divide it to several time slices
  for (t in 1:Ts) {
    # compute under each topic
    for (k in k_index) {
      index <- which(Time_slices == t)
      # get the most M probable words
      words.sorted <- order(model$beta$beta_byT[[t]][k,], decreasing = TRUE)
      words.sorted <- words.sorted[sapply(words.sorted, p_1, documents, index)>0]
      for (i in 2:M) {
        for (j in 1:(i-1)) {
          if(p_1(words.sorted[j], documents,index)==0 | p_1(words.sorted[i], documents,index)==0) next#print("error")
          coher <- coher+PMI_metric(words.sorted[c(i,j)], documents, index)
        }
      }
    }
  }
  return(2*coher/(M*(M-1)))
}

UMass_metric <- function(words, documents, index){
  return(log((p_2(words,documents,index)+1/length(index))/p_1(words[2], documents,index)))
}

coherence_score <- function(model, M, mod="CDTM", out=NULL, K=0, Ts=0, each_topic=0) {
  #' Calculate UMass coherence score for topic quality evaluation
  #' 
  #' @param model trained topic model object
  #' @param M integer number of top words to consider for each topic
  #' @param mod character model type ("CDTM", "STM", or "DLTM")
  #' @param out list containing documents and metadata (required for STM/DLTM)
  #' @param K integer number of topics (required for STM/DLTM)
  #' @param Ts integer number of time slices (required for DLTM)
  #' @param each_topic integer specific topic to evaluate (0 for all topics)
  #' @return numeric average UMass coherence score
  if (each_topic==0) {
    k_index <- 1:K
  }else{k_index <- each_topic}
  if (mod == "STM") {
    models_stm <- model
    if(min(out$meta$Time_slices)==0){Time_slices=out$meta$Time_slices+1
    }else Time_slices <- out$meta$Time_slices
    K <- models_stm[[1]]$settings$dim$K
    documents <- out$documents
    coher <- 0
    # compute under each topic
    Ts <- max(Time_slices)
    for (t in 1:Ts) {
      model_stm <- models_stm[[t]]
      for (k in k_index) {
        # get the most M probable words
        words.sorted <- order(model_stm$beta$logbeta[[1]][k,], decreasing = TRUE)[1:M]
        for (i in 2:M) {
          for (j in 1:(i-1)) {
            index <- which(Time_slices == t)
            if(p_1(words.sorted[j], documents, index)==0) next
            coher <- coher+UMass_metric(words.sorted[c(i,j)], documents, index)
          }
        }
      }
    }
    return(2*coher/(M*(M-1)))
  }else if (mod == "DLTM"){
    documents <- out$documents
    coher <- 0
    for (k in k_index) {
      # compute under each topic
      for (t in 1:Ts) {
        index <- which(out$meta$Time_slices == t)
        # get the most M probable words
        words.sorted <- order(model[[k]][,t], decreasing = TRUE)
        words.sorted <- words.sorted[sapply(words.sorted, p_1, documents, index)>0]
        for (i in 2:M) {
          for (j in 1:(i-1)) {
            # Sys.sleep(.1)
            if(p_1(words.sorted[j], documents, index)==0) next
            coher <- coher+UMass_metric(words.sorted[c(i,j)], documents, index)
          }
        }
      }
    }
    return(2*coher/(M*(M-1)))
  }
  
  if(min(model$settings$beta$time_slices)==0){Time_slices=model$settings$beta$time_slices+1
  }else Time_slices <- model$settings$beta$time_slices
  Ts <- model$settings$dim$Ts
  K <- model$settings$dim$K
  D <- dim(model$theta)[1]
  documents <- out$documents
  coher <- 0
  # first we need to divide it to several time slices
  for (t in 1:Ts) {
    # compute under each topic
    for (k in k_index) {
      index <- which(Time_slices == t)
      # get the most M probable words
      words.sorted <- order(model$beta$beta_byT[[t]][k,], decreasing = TRUE)
      words.sorted <- words.sorted[sapply(words.sorted, p_1, documents, index)>0]
      for (i in 2:M) {
        for (j in 1:(i-1)) {
          if(p_1(words.sorted[j], documents,index)==0) next#print("error")
          coher <- coher+UMass_metric(words.sorted[c(i,j)], documents, index)
        }
      }
    }
  }
  return(2*coher/(M*(M-1)))
}


coherence_score_k <- function(model, M, k, mod="CDTM", out=NULL) {
  if(min(model$settings$beta$time_slices)==0){Time_slices=model$settings$beta$time_slices+1
  }else Time_slices <- model$settings$beta$time_slices
  Ts <- model$settings$dim$Ts
  K <- model$settings$dim$K
  D <- dim(model$theta)[1]
  documents <- out$documents
  coher <- 0
  # first we need to divide it to several time slices
  for (t in 1:Ts) {
    # compute under each topic
    index <- which(Time_slices == t)
    # get the most M probable words
    words.sorted <- order(model$beta$beta_byT[[t]][k,], decreasing = TRUE)
    words.sorted <- words.sorted[sapply(words.sorted, p_1, documents, index)>0]
    for (i in 2:M) {
      for (j in 1:(i-1)) {
        if(p_1(words.sorted[j], documents,index)==0) next#print("error")
        coher <- coher+UMass_metric(words.sorted[c(i,j)], documents, index)
      }
    }
  }
  return(coher)
}

p_1 <- function(word, documents,index) {
  #' Calculate probability of word appearing in documents
  #' 
  #' @param word integer word index
  #' @param documents list of documents in CDTM format
  #' @param index vector of document indices to consider
  #' @return numeric probability of word appearing in specified documents
  count <- 0
  for (d in index) {
    count <- count+as.integer(word %in% documents[[d]][1,])
  }
  return(count/max(length(index),1))
}

p_2 <- function(words, documents,index) {
  #' Calculate probability of two words co-occurring in documents
  #' 
  #' @param words vector of two word indices
  #' @param documents list of documents in CDTM format
  #' @param index vector of document indices to consider
  #' @return numeric probability of both words appearing together in specified documents
  count <- 0
  for (d in index) {
    count <- count+as.integer((words[1] %in% documents[[d]][1,]) & (words[2] %in% documents[[d]][1,]))
  }
  return(count/max(length(index),1))
}
