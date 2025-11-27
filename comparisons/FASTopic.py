"""
FASTopic Implementation for CDTM Comparison

This script implements FASTopic for comparison with CDTM.
FASTopic is a fast neural topic model implementation.

SETUP INSTRUCTIONS:
1. Install FASTopic package:
   pip install fastopic>=0.1.0
2. Install additional dependencies:
   pip install torch transformers sentence-transformers gensim
3. The FASTopic package will be automatically downloaded and installed

FASTopic is a pip package, so no manual download is required.
The FASTopic folder in comparisons/ contains additional documentation
and is excluded from git tracking.
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Suppress tokenizer warnings

import re
import random
import numpy as np
import pandas as pd
from itertools import combinations
from fastopic import FASTopic
from topmost.preprocess import Preprocess

# Model parameters (hardcoded)
num_topics = 8
epochs = 50
learning_rate = 0.01
seed = 1

def set_global_seed(seed: int) -> None:
    """
    Set seeds and determinism flags across common libraries for reproducibility.
    Note: Full determinism on GPU is not always guaranteed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    # CUDA and TF determinism knobs (effective when those frameworks are used)
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)

    # Best-effort seeding for PyTorch if available
    try:
        import torch  # type: ignore
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass
    except Exception:
        pass

    # Best-effort seeding for TensorFlow if available
    try:
        import tensorflow as tf  # type: ignore
        try:
            tf.random.set_seed(seed)
        except Exception:
            pass
        try:
            # Newer TF API
            from tensorflow.python.framework import random_seed as tf_random_seed  # type: ignore
            tf_random_seed.set_seed(seed)
        except Exception:
            pass
        try:
            # TF 2.12+ determinism flag
            tf.config.experimental.enable_op_determinism(True)  # type: ignore
        except Exception:
            pass
    except Exception:
        pass

# Set seed early, before any heavy library initialization
set_global_seed(seed)

# Load data
data1 = pd.read_csv("../data_cut_conf_filtered_by_bert.csv")
data2 = pd.read_csv("../data_cut_journal.csv")
data = pd.concat([data1, data2], ignore_index=True)

abstract = data.abstract.to_list()
year = data.year.to_list()

# Preprocess the documents once
preprocess = Preprocess(vocab_size=1000)
preprocessed_docs = preprocess.preprocess(abstract)

# Initialize FASTopic model with performance optimizations
model = FASTopic(
    num_topics=num_topics,
    preprocess=preprocess,
    verbose=False,
    low_memory=True,  # Use low memory mode for faster processing
    low_memory_batch_size=2000  # Batch size for low memory mode
)

# Train the model
top_words, doc_topic_dist = model.fit_transform(
    abstract, 
    epochs=epochs, 
    learning_rate=learning_rate
)

# Print essential topic information
print("="*60)
print("FASTOPIC RESULTS")
print("="*60)
print(f"Parameters: num_topics={num_topics}, vocab_size=1000, epochs={epochs}, learning_rate={learning_rate}")
print()
print(f"Total documents: {len(abstract):,}")
print(f"Number of topics: {num_topics}")
print()

# Topic distribution (based on document-topic assignments)
topic_assignments = doc_topic_dist.argmax(axis=1)
topic_counts = pd.Series(topic_assignments).value_counts().sort_index()
print("Topic Distribution:")
for topic_id, count in topic_counts.items():
    print(f"  Topic {topic_id}: {count:,} documents ({count/len(topic_assignments)*100:.1f}%)")
print()

# Top words for each topic
print("Top Words for Each Topic:")
print("-" * 40)
for topic_id in range(num_topics):
    topic_info = model.get_topic(topic_id)
    top_words_list = [word for word, _ in topic_info[:5]]  # Top 5 words
    print(f"Topic {topic_id}: {', '.join(top_words_list)}")
print("="*60)

# Calculate evaluation metrics
from gensim.models.coherencemodel import CoherenceModel
from gensim import corpora

def calculate_coherence_score_fastopic(model, preprocessed_docs, metric="u_mass"):
    """
    Calculate coherence score for FASTopic model.
    """
    # Use already preprocessed documents to avoid reprocessing
    train_bow = preprocessed_docs["train_bow"]
    vocab = preprocessed_docs["vocab"]
    
    # Convert sparse matrix to list of token lists
    tokens = []
    for i in range(train_bow.shape[0]):
        doc_tokens = []
        for j in range(train_bow.shape[1]):
            if train_bow[i, j] > 0:
                # Add the word 'vocab[j]' train_bow[i, j] times
                doc_tokens.extend([vocab[j]] * int(train_bow[i, j]))
        tokens.append(doc_tokens)
    
    # Create dictionary and corpus
    dictionary = corpora.Dictionary(tokens)
    corpus = [dictionary.doc2bow(token) for token in tokens]
    
    # Get topic words from FASTopic
    topic_words = []
    for topic_id in range(num_topics):
        topic_info = model.get_topic(topic_id)
        if topic_info:
            # Filter out poor quality words
            topic_words_list = [word for word, _ in topic_info[:10] 
                              if word and word.strip() and word != 'na' and len(word) > 1]
            
            # Convert to token IDs for coherence calculation
            topic_token_ids = [dictionary.token2id[w] for w in topic_words_list if w in dictionary.token2id]
            if len(topic_token_ids) >= 3:  # Only add if we have at least 3 valid token IDs
                topic_words.append(topic_token_ids)
    
    # Check if we have enough topics for coherence calculation
    if len(topic_words) < 2:
        print(f"Warning: Only {len(topic_words)} topics available for coherence calculation")
        return 0.0
    
    coherence_model = CoherenceModel(topics=topic_words,
                                    texts=tokens,
                                    corpus=corpus,
                                    dictionary=dictionary,
                                    coherence=metric)
    coherence = coherence_model.get_coherence()
    return coherence

def calculate_diversity_jaccard_fastopic(model, n_words=200):
    """
    Calculate the refined diversity Jaccard-index for a FASTopic model.
    
    Parameters:
    - model: A trained FASTopic model.
    - n_words: Number of top words per topic to consider for diversity calculation.
    
    Returns:
    - Average Jaccard similarity between topics (as defined in original paper).
    """
    # Extract top n_words for each topic using FASTopic methods
    topic_words = []
    
    # Try get_top_words() method first (from FASTopic README)
    try:
        # Get top words for all topics at once
        all_top_words = model.get_top_words(top_n=n_words)
        
        for topic_id in range(num_topics):
            if topic_id < len(all_top_words):
                topic_info = all_top_words[topic_id]
                words = [word for word, _ in topic_info 
                        if word and word.strip() and word != 'na' and len(word) > 1]
                
                if len(words) >= 2:
                    topic_words.append(set(words))
    
    except Exception as e:
        # Try get_beta() method as fallback
        try:
            beta = model.get_beta()  # Shape: (num_topics, vocab_size)
            vocab = preprocessed_docs["vocab"]
            
            for topic_id in range(num_topics):
                topic_dist = beta[topic_id]
                top_indices = topic_dist.argsort()[-n_words:][::-1]
                
                words = []
                for idx in top_indices:
                    if idx < len(vocab) and vocab[idx] and vocab[idx].strip() and vocab[idx] != 'na' and len(vocab[idx]) > 1:
                        words.append(vocab[idx])
                
                if len(words) >= 2:
                    topic_words.append(set(words))
        
        except Exception as e2:
            # Final fallback to get_topic method (limited to 5 words)
            for topic_id in range(num_topics):
                topic_info = model.get_topic(topic_id)
                if topic_info:
                    words = [word for word, _ in topic_info 
                            if word and word.strip() and word != 'na' and len(word) > 1]
                    if len(words) >= 2:
                        topic_words.append(set(words))
    
    if len(topic_words) < 2:
        print(f"Warning: Only {len(topic_words)} topics available for diversity calculation")
        return 0.0  # Need at least 2 topics with valid words
    
    # Compute pairwise Jaccard similarities between topics
    total_similarity = 0.0
    num_pairs = 0
    for i, j in combinations(range(len(topic_words)), 2):
        set_i = topic_words[i]
        set_j = topic_words[j]
        intersection = len(set_i & set_j)
        union = len(set_i | set_j)
        if union == 0:
            similarity = 0.0
        else:
            similarity = intersection / union
        total_similarity += similarity
        num_pairs += 1
    
    # Compute average Jaccard similarity
    average_similarity = total_similarity / num_pairs if num_pairs > 0 else 0.0
    
    # Return average Jaccard similarity (as defined in original paper)
    return average_similarity

# Calculate and print evaluation scores
print("\n" + "="*60)
print("EVALUATION SCORES")
print("="*60)

# Coherence scores (using preprocessed data to avoid reprocessing)
c_npmi_score = calculate_coherence_score_fastopic(model, preprocessed_docs, metric="c_npmi")
u_mass_score = calculate_coherence_score_fastopic(model, preprocessed_docs, metric="u_mass")
diversity_score = calculate_diversity_jaccard_fastopic(model)

print(f"Coherence Score (c_npmi): {c_npmi_score:.4f}")
print(f"Coherence Score (u_mass): {u_mass_score:.4f}")
print(f"Diversity Score (Jaccard): {diversity_score:.4f}")
print("="*60)