"""
BERTopic Implementation for CDTM Comparison

This script implements BERTopic for comparison with CDTM.
BERTopic is a topic modeling technique that leverages BERT embeddings.

SETUP INSTRUCTIONS:
1. Install BERTopic package:
   pip install bertopic>=0.15.0
2. Install additional dependencies:
   pip install umap-learn hdbscan sentence-transformers
3. The BERTopic package will be automatically downloaded and installed

BERTopic is a pip package, so no manual download is required.
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Suppress tokenizer warnings

import argparse
import re
import pandas as pd
import numpy as np
import random
from itertools import combinations
from bertopic import BERTopic

# Set seeds for reproducibility
SEED = 0
np.random.seed(SEED)
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

# Parse command line arguments
parser = argparse.ArgumentParser(description='BERTopic with tunable parameters')
parser.add_argument('--min_topic_size', type=int, default=20, 
                    help='Minimum number of documents per topic (default: 20)')
parser.add_argument('--nr_topics', type=int, default=10, 
                    help='Number of topics to merge down to (default: 8)')
parser.add_argument('--min_cluster_size', type=int, default=10, 
                    help='Minimum cluster size for HDBSCAN (default: 10)')
parser.add_argument('--min_samples', type=int, default=5, 
                    help='Minimum samples for HDBSCAN (default: 5)')
parser.add_argument('--cluster_selection_epsilon', type=float, default=0.0, 
                    help='Cluster selection epsilon for HDBSCAN (default: 0.0)')
parser.add_argument('--cluster_selection_method', type=str, default='eom', 
                    choices=['eom', 'leaf'], help='HDBSCAN cluster selection method (default: eom)')
parser.add_argument('--seed', type=int, default=1, 
                    help='Random seed for reproducibility (default: 42)')
args = parser.parse_args()

# Update seed if provided via command line
SEED = args.seed
np.random.seed(SEED)
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

# https://maartengr.github.io/BERTopic/getting_started/topicsovertime/topicsovertime.html
data1 = pd.read_csv("../data_cut_conf_filtered_by_bert.csv")
data2 = pd.read_csv("../data_cut_journal.csv")
data = pd.concat([data1, data2], ignore_index=True)

abstract = data.abstract.to_list()
year = data.year.to_list()

from hdbscan import HDBSCAN
from umap import UMAP

# Create UMAP model with seed for reproducibility
umap_model = UMAP(
    n_neighbors=15,
    n_components=5,
    min_dist=0.0,
    metric='cosine',
    random_state=SEED
)

# Create HDBSCAN model with custom parameters
hdbscan_model = HDBSCAN(
    min_cluster_size=args.min_cluster_size,
    min_samples=args.min_samples,
    cluster_selection_epsilon=args.cluster_selection_epsilon,
    cluster_selection_method=args.cluster_selection_method
)

topic_model = BERTopic(
    top_n_words=200,
    min_topic_size=args.min_topic_size,   # From command line argument
    nr_topics=args.nr_topics,             # From command line argument
    umap_model=umap_model,                # Custom UMAP model with seed
    hdbscan_model=hdbscan_model,          # Custom HDBSCAN model with seed
    verbose=False                         # Reduce verbose output
)
topics, probs = topic_model.fit_transform(abstract)

# Print essential topic information
print("="*60)
print("BERTOPIC RESULTS")
print("="*60)
print(f"Parameters: min_topic_size={args.min_topic_size}, nr_topics={args.nr_topics}")
print(f"HDBSCAN: min_cluster_size={args.min_cluster_size}, min_samples={args.min_samples}")
print(f"HDBSCAN: epsilon={args.cluster_selection_epsilon}, method={args.cluster_selection_method}")
print(f"Random seed: {SEED}")
print()
print(f"Total documents: {len(topics):,}")
print(f"Number of topics: {len(set(topics))}")
print()

# Topic distribution
topic_counts = pd.Series(topics).value_counts().sort_index()
print("Topic Distribution:")
for topic_id, count in topic_counts.items():
    if topic_id == -1:
        print(f"  Topic {topic_id} (outliers): {count:,} documents ({count/len(topics)*100:.1f}%)")
    else:
        print(f"  Topic {topic_id}: {count:,} documents ({count/len(topics)*100:.1f}%)")
print()

# Top words for each topic
print("Top Words for Each Topic:")
print("-" * 40)
for topic_id in sorted(set(topics)):
    if topic_id == -1:
        continue
    topic_words = topic_model.get_topic(topic_id)
    top_words = [word for word, _ in topic_words[:5]]  # Top 5 words
    print(f"Topic {topic_id}: {', '.join(top_words)}")
print("="*60)

topics_over_time = topic_model.topics_over_time(abstract, year, nr_bins=20)

fig1 = topic_model.visualize_topics_over_time(topics_over_time, top_n_topics=20)
fig2 = topic_model.visualize_topics_over_time(topics_over_time, topics=[9, 10, 72, 83, 87, 91])
fig1.write_image("topics_over_time.pdf", format="pdf", engine="kaleido")


from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora.dictionary import Dictionary
from gensim import corpora

def calculate_coherence_score(topic_model, docs, metric="u_mass"):
    # Preprocess documents
    cleaned_docs = topic_model._preprocess_text(docs)
    # Extract vectorizer and tokenizer from BERTopic
    vectorizer = topic_model.vectorizer_model
    tokenizer = vectorizer.build_tokenizer()
    # Extract features for Topic Coherence evaluation
    words = vectorizer.get_feature_names_out()
    # depending on the version and if you get an error use commented out code below:
    # words = vectorizer.get_feature_names()
    tokens = [tokenizer(doc) for doc in cleaned_docs]
    dictionary = corpora.Dictionary(tokens)
    corpus = [dictionary.doc2bow(token) for token in tokens]
    
    # Get actual topic words from the trained model (excluding outliers)
    unique_topics = set(topic_model.topics_)
    valid_topics = [t for t in unique_topics if t != -1]  # Exclude outliers
    
    topic_words = []
    for topic_id in valid_topics:
        # Get top words for this topic from BERTopic
        topic_word_scores = topic_model.get_topic(topic_id)
        if topic_word_scores:  # Check if topic has words
            # Filter out empty strings, 'na', and very short words
            topic_words_list = [word for word, _ in topic_word_scores[:10] 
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
                                    coherence=metric) # {'u_mass', 'c_v', 'c_uci', 'c_npmi'},
    coherence = coherence_model.get_coherence()
    return coherence



def calculate_refined_diversity_jaccard(topic_model, n_words=200):
    """
    Calculate the refined diversity Jaccard-index for a BERTopic model.
    
    Parameters:
    - topic_model: A trained BERTopic model.
    - n_words: Number of top words per topic to consider for diversity calculation.
    
    Returns:
    - Average Jaccard similarity between topics (as defined in original paper).
    """
    # Get valid topics (excluding outliers)
    unique_topics = set(topic_model.topics_)
    valid_topics = [t for t in unique_topics if t != -1]
    
    if len(valid_topics) < 2:
        return 0.0  # Need at least 2 topics for diversity calculation
    
    # Extract top n_words for each valid topic
    topic_words = []
    for topic_id in valid_topics:
        words_with_scores = topic_model.get_topic(topic_id)
        if words_with_scores:
            # Filter out poor quality words (same as coherence function)
            words = [word for word, _ in words_with_scores[:n_words] 
                    if word and word.strip() and word != 'na' and len(word) > 1]
            if len(words) >= 3:  # Only include topics with at least 3 valid words
                topic_words.append(set(words))
    
    if len(topic_words) < 2:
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

# Coherence scores
c_npmi_score = calculate_coherence_score(topic_model, abstract, metric="c_npmi")
u_mass_score = calculate_coherence_score(topic_model, abstract, metric="u_mass")
diversity_score = calculate_refined_diversity_jaccard(topic_model)

print(f"Coherence Score (c_npmi): {c_npmi_score:.4f}")
print(f"Coherence Score (u_mass): {u_mass_score:.4f}")
print(f"Diversity Score (Jaccard): {diversity_score:.4f}")
print("="*60)
