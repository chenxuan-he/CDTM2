"""
Dynamic Embedded Topic Model (DETM) Implementation for CDTM Comparison

This script implements DETM for comparison with CDTM.
The implementation uses the official DETM code.

SETUP INSTRUCTIONS:
1. Download the official DETM code from:
   https://github.com/adjidieng/DETM
2. Extract the downloaded folder and rename it to 'DETM'
3. Place it in the comparisons/ directory
4. Follow the official DETM installation instructions to prepare dependencies
5. Install required Python packages:
   pip install torch scipy nltk scikit-learn

The DETM folder contains the core DETM implementation
and is excluded from git tracking due to its size.
"""

import pandas as pd
import numpy as np
import re
import os
import scipy.io
import pickle
import torch
from collections import Counter
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk
import random
from sklearn.model_selection import train_test_split
from DETM.detm import DETM  # From DETM implementation
from DETM.data import get_data  
from collections import defaultdict

nltk.download('stopwords')
nltk.download('punkt')


# --- Step 1: Load and combine data ---
def load_and_combine_data():
    """Replicates R data loading process"""
    data_cut_journal = pd.read_csv("../data_cut_journal.csv")
    data_cut_bert = pd.read_csv("../data_cut_conf_filtered_by_bert.csv")
    combined_data = pd.concat([data_cut_journal, data_cut_bert], axis=0, ignore_index=True)
    print(f"Loaded {len(combined_data)} documents")
    return combined_data

# --- Step 2: Preprocessing and data preparation for DETM ---
def prepare_detm_data(df, time_col='year', text_col='abstract', output_dir='DETM_data'):
    """Prepare data in DETM format with temporal splits"""
    os.makedirs(output_dir, exist_ok=True)
    # Preprocess text
    def preprocess(text):
        text = re.sub(r'[^a-zA-Z\s]', '', str(text)).lower()
        tokens = word_tokenize(text)
        return [word for word in tokens 
                if word not in stopwords.words('english') 
                and len(word) > 2]
    df['tokens'] = df[text_col].apply(preprocess)
    # Build vocabulary
    vocab = sorted(set([word for tokens in df['tokens'] for word in tokens]))
    vocab_size = len(vocab)
    word2id = {word: idx for idx, word in enumerate(vocab)}
    print(f"Vocabulary size: {vocab_size}")
    # Save vocabulary
    with open(os.path.join(output_dir, 'vocab.pkl'), 'wb') as f:
        pickle.dump(vocab, f)
    # Map time to indices
    time_bins = sorted(df[time_col].unique())
    time_to_idx = {t: idx for idx, t in enumerate(time_bins)}
    df['time_idx'] = df[time_col].map(time_to_idx)
    # Convert documents to BOW format
    def doc_to_bow(tokens):
        counter = Counter(tokens)
        word_ids = [word2id[word] for word in counter.keys() if word in word2id]
        counts = [count for word, count in counter.items() if word in word2id]
        return np.array(word_ids, dtype=np.int16), np.array(counts, dtype=np.int16)
    all_docs = df['tokens'].apply(doc_to_bow).tolist()
    all_tokens = [doc[0] for doc in all_docs]
    all_counts = [doc[1] for doc in all_docs]
    all_times = df['time_idx'].values.astype(np.int16)
    # Temporal split (70% train, 15% validation, 15% test)
    time_sorted_idx = np.argsort(all_times)
    total_docs = len(all_times)
    train_end = int(0.7 * total_docs)
    valid_end = int(0.85 * total_docs)
    # Split indices
    train_idx = time_sorted_idx[:train_end]
    valid_idx = time_sorted_idx[train_end:valid_end]
    test_idx = time_sorted_idx[valid_end:]
    # Create dataset splits
    splits = {
        'train': {'tokens': [all_tokens[i] for i in train_idx],
                  'counts': [all_counts[i] for i in train_idx],
                  'times': all_times[train_idx]},
        'valid': {'tokens': [all_tokens[i] for i in valid_idx],
                  'counts': [all_counts[i] for i in valid_idx],
                  'times': all_times[valid_idx]},
        'test': {'tokens': [all_tokens[i] for i in test_idx],
                 'counts': [all_counts[i] for i in test_idx],
                 'times': all_times[test_idx]}}
    # Save splits in DETM format
    for split in ['train', 'valid', 'test']:
        data = splits[split]
        scipy.io.savemat(os.path.join(output_dir, f'bow_{split}_tokens.mat'), 
                         {'tokens': np.array(data['tokens'], dtype=object)},
                         do_compression=True)
        scipy.io.savemat(os.path.join(output_dir, f'bow_{split}_counts.mat'), 
                         {'counts': np.array(data['counts'], dtype=object)},
                         do_compression=True)
        scipy.io.savemat(os.path.join(output_dir, f'bow_{split}_timestamps.mat'), 
                         {'timestamps': data['times']},
                         do_compression=True)
    # For test set, create halves (required by DETM)
    test_data = splits['test']
    tokens1, counts1, tokens2, counts2 = [], [], [], []
    for token_list, count_list in zip(test_data['tokens'], test_data['counts']):
        # Create random halves
        t1, c1, t2, c2 = [], [], [], []
        for t, c in zip(token_list, count_list):
            if c == 1:
                # Randomly assign single-count words
                if random.random() > 0.5:
                    t1.append(t)
                    c1.append(1)
                else:
                    t2.append(t)
                    c2.append(1)
            else:
                # Split counts
                c1_val = random.randint(0, c)
                c2_val = c - c1_val
                if c1_val > 0:
                    t1.append(t)
                    c1.append(c1_val)
                if c2_val > 0:
                    t2.append(t)
                    c2.append(c2_val)
        tokens1.append(np.array(t1, dtype=np.int16))
        counts1.append(np.array(c1, dtype=np.int16))
        tokens2.append(np.array(t2, dtype=np.int16))
        counts2.append(np.array(c2, dtype=np.int16))
    # Save test halves
    scipy.io.savemat(os.path.join(output_dir, 'bow_ts_h1_tokens.mat'), 
                     {'tokens': np.array(tokens1, dtype=object)},
                     do_compression=True)
    scipy.io.savemat(os.path.join(output_dir, 'bow_ts_h1_counts.mat'), 
                     {'counts': np.array(counts1, dtype=object)},
                     do_compression=True)
    scipy.io.savemat(os.path.join(output_dir, 'bow_ts_h2_tokens.mat'), 
                     {'tokens': np.array(tokens2, dtype=object)},
                     do_compression=True)
    scipy.io.savemat(os.path.join(output_dir, 'bow_ts_h2_counts.mat'), 
                     {'counts': np.array(counts2, dtype=object)},
                     do_compression=True)  
    print(f"Data prepared in {output_dir} directory")
    return output_dir, vocab_size, len(time_bins)


# --- Step 3: Train DETM Model ---
class Args:
    def __init__(self, num_topics, num_times, vocab_size, rho_size, emb_size, 
                 t_hidden_size=800, eta_hidden_size=800, enc_drop=0.25, eta_drop=.1,
                 eta_nlayers=2, delta=0.01, train_embeddings=True, theta_act='relu'):
        self.num_topics = num_topics
        self.num_times = num_times
        self.vocab_size = vocab_size
        self.t_hidden_size = t_hidden_size
        self.eta_hidden_size = eta_hidden_size
        self.rho_size = rho_size
        self.emb_size = emb_size
        self.enc_drop = enc_drop
        self.eta_drop = eta_drop
        self.eta_nlayers = eta_nlayers
        self.delta = delta
        self.train_embeddings = train_embeddings
        self.theta_act = theta_act

# Training function
def train_detm(data_path, num_topics, num_times, vocab_size, device, epochs=100):
    # Create arguments
    args = Args(
        num_topics=num_topics,
        num_times=num_times,
        vocab_size=vocab_size,
        rho_size=300,
        emb_size=300,
        t_hidden_size=800,
        eta_hidden_size=800,
        enc_drop=0.25,
        eta_drop=0.1,
        eta_nlayers=2,
        delta=0.01,
        train_embeddings=True,
        theta_act='relu'
    )
    # Initialize model
    model = DETM(args, device).to(device)
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # Load data
    train_data = load_split_data(data_path, 'train')
    valid_data = load_split_data(data_path, 'valid')
    num_docs = len(train_data['times'])
    # Precompute rnn_inp (average normalized bows per time slice)
    rnn_inp = compute_rnn_input(train_data, num_times, vocab_size).to(device)
    # Training loop
    for epoch in range(epochs):
        model.train()
        total_nelbo = 0 
        # Create batches
        batch_size = 512
        num_batches = (len(train_data['times']) + batch_size - 1) // batch_size
        indices = torch.randperm(len(train_data['times']))
        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(train_data['times']))
            batch_indices = indices[start_idx:end_idx] 
            # Get batch data
            bows = train_data['bows'][batch_indices].to(device)
            norm_bows = train_data['norm_bows'][batch_indices].to(device)
            times = train_data['times'][batch_indices].to(device) 
            # Forward pass
            optimizer.zero_grad()
            nelbo, nll, kl_alpha, kl_eta, kl_theta = model(
                bows, norm_bows, times, rnn_inp, num_docs
            )   
            # Backward pass
            nelbo.backward()
            optimizer.step()
            total_nelbo += nelbo.item()
        # Print training loss
        avg_nelbo = total_nelbo / num_batches
        print(f'Epoch {epoch+1}/{epochs} - Train NELBO: {avg_nelbo:.4f}')
        # Validation
        model.eval()
        with torch.no_grad():
            valid_bows = valid_data['bows'].to(device)
            valid_norm_bows = valid_data['norm_bows'].to(device)
            valid_times = valid_data['times'].to(device)    
            valid_nelbo, _, _, _, _ = model(
                valid_bows, valid_norm_bows, valid_times, rnn_inp, num_docs
            )
            print(f'Epoch {epoch+1}/{epochs} - Valid NELBO: {valid_nelbo.item():.4f}')
    return model

# # Helper function to compute RNN input
# def compute_rnn_input(data, num_times, vocab_size):
#     rnn_inp = torch.zeros(num_times, vocab_size)
#     times = data['times'].numpy()
#     norm_bows = data['norm_bows'].numpy()
#     for t in range(num_times):
#         mask = (times == t)
#         if np.sum(mask) > 0:
#             rnn_inp[t] = torch.from_numpy(norm_bows[mask].mean(axis=0))
#     return rnn_inp

def compute_rnn_input(data, num_times, vocab_size):
    """Compute average BOW per time slice for RNN input"""
    rnn_inp = torch.zeros(num_times, vocab_size)
    times = data['times'].numpy()
    norm_bows = data['norm_bows'].numpy()
    for t in range(num_times):
        mask = (times == t)
        if np.sum(mask) > 0:
            rnn_inp[t] = torch.from_numpy(norm_bows[mask].mean(axis=0))
    return rnn_inp

# # Helper function to load data split
# def load_split_data(data_path, split):
#     tokens = scipy.io.loadmat(f'{data_path}/bow_{split}_tokens.mat')['tokens'].squeeze()
#     counts = scipy.io.loadmat(f'{data_path}/bow_{split}_counts.mat')['counts'].squeeze()
#     times = scipy.io.loadmat(f'{data_path}/bow_{split}_timestamps.mat')['timestamps'].squeeze()
#     # Convert to dense tensors
#     vocab_size = len(open(f'{data_path}/vocab.pkl').readlines())
#     bows = []
#     norm_bows = []
#     for i in range(len(tokens)):
#         bow = np.zeros(vocab_size)
#         bow[tokens[i]] = counts[i]
#         bows.append(bow)
#         total = bow.sum()
#         norm_bows.append(bow / total if total > 0 else bow)
#     return {
#         'bows': torch.tensor(np.array(bows), dtype=torch.float32),
#         'norm_bows': torch.tensor(np.array(norm_bows), dtype=torch.float32),
#         'times': torch.tensor(times, dtype=torch.long)
#     }

def calculate_topic_diversity(model, vocab, top_n=200):
    """
    Calculate refined topic diversity using Jaccard index for each time slice
    
    Args:
        model: Trained DETM model
        vocab: List of vocabulary words
        top_n: Number of top words to consider per topic
    
    Returns:
        diversity_scores: List of diversity scores for each time slice
        avg_diversity: Average diversity across all time slices
    """
    # Get topic-word distributions
    with torch.no_grad():
        alpha = model.mu_q_alpha
        beta = model.get_beta(alpha)  # Shape: (num_times, num_topics, vocab_size)
        beta = beta.cpu().numpy()
    num_topics, num_times, vocab_size = beta.shape
    diversity_scores = []
    for t in range(num_times):
        # Get top words for each topic at this time slice
        topic_sets = []
        for k in range(num_topics):
            top_indices = beta[k, t].argsort()[-top_n:][::-1]
            topic_words = [vocab[idx] for idx in top_indices]
            topic_sets.append(set(topic_words))
        # Calculate pairwise Jaccard similarities
        pairwise_jaccards = []
        for i in range(num_topics):
            for j in range(i+1, num_topics):
                intersection = len(topic_sets[i] & topic_sets[j])
                union = len(topic_sets[i] | topic_sets[j])
                jaccard = intersection / union if union > 0 else 0
                pairwise_jaccards.append(jaccard)
        # Calculate diversity as 1 minus average Jaccard similarity
        avg_jaccard = np.mean(pairwise_jaccards) if pairwise_jaccards else 0
        diversity = avg_jaccard
        diversity_scores.append(diversity)
    # Calculate average diversity across all time slices
    avg_diversity = np.mean(diversity_scores)
    return diversity_scores, avg_diversity


def load_split_data(data_path, split):
    """Load a data split (train/valid/test)"""
    # Load vocabulary to get size
    vocab_file = os.path.join(data_path, 'vocab.pkl')
    with open(vocab_file, 'rb') as f:
        vocab = pickle.load(f)
    vocab_size = len(vocab)
    # Load tokens, counts, and times
    tokens = scipy.io.loadmat(os.path.join(data_path, f'bow_{split}_tokens.mat'))['tokens'].squeeze()
    counts = scipy.io.loadmat(os.path.join(data_path, f'bow_{split}_counts.mat'))['counts'].squeeze()
    times = scipy.io.loadmat(os.path.join(data_path, f'bow_{split}_timestamps.mat'))['timestamps'].squeeze()
    # Convert to dense tensors
    bows = []
    norm_bows = []
    for i in range(len(tokens)):
        # Handle empty documents
        if tokens[i].size == 0:
            bow_vec = np.zeros(vocab_size)
            bows.append(bow_vec)
            norm_bows.append(bow_vec)
            continue
        # Handle scalar values
        if tokens[i].ndim == 0:
            word_indices = np.array([tokens[i]])
            word_counts = np.array([counts[i]])
        else:
            word_indices = tokens[i].astype(int)
            word_counts = counts[i]
        
        bow_vec = np.zeros(vocab_size)
        bow_vec[word_indices] = word_counts
        bows.append(bow_vec)
        
        total_words = word_counts.sum()
        norm_bow = bow_vec / total_words if total_words > 0 else bow_vec
        norm_bows.append(norm_bow)
    return {
        'bows': torch.tensor(np.array(bows), dtype=torch.float32),
        'norm_bows': torch.tensor(np.array(norm_bows), dtype=torch.float32),
        'times': torch.tensor(times, dtype=torch.long)
    }
    

def get_document_frequency(data, word, word2=None):
    """Calculate document frequency for a word or pair of words"""
    word = int(word)  # Ensure we're working with integers
    if word2 is None:
        # Single word frequency
        return sum(1 for doc in data if word in doc)
    else:
        word2 = int(word2)
        # Co-occurrence frequency
        return sum(1 for doc in data if word in doc and word2 in doc)

# def get_document_frequency(data, word, word2=None):
#     """Calculate document frequency for a word or pair of words"""
#     if word2 is None:
#         # Single word frequency
#         return sum(1 for doc in data if word in doc)
#     else:
#         # Co-occurrence frequency
#         return sum(1 for doc in data if word in doc and word2 in doc)

# def get_document_frequency(data, wi, wj=None):
#     if wj is None:
#         D_wi = 0
#         for l in range(len(data)):
#             doc = data[l].squeeze(0)
#             if len(doc) == 1: 
#                 continue
#                 #doc = [doc.squeeze()]
#             else:
#                 doc = doc.squeeze()
#             if wi in doc:
#                 D_wi += 1
#         return D_wi
#     D_wj = 0
#     D_wi_wj = 0
#     for l in range(len(data)):
#         doc = data[l].squeeze(0)
#         if len(doc) == 1: 
#             doc = [doc.squeeze()]
#         else:
#             doc = doc.squeeze()
#         if wj in doc:
#             D_wj += 1
#             if wi in doc:
#                 D_wi_wj += 1
#     return D_wj, D_wi_wj 

def calculate_topic_npmi(model, data_path, device, top_n=10):
    """Calculate NPMI for all time slices"""
    # Load training data
    train_data = load_split_data(data_path, 'train')
    
    # Load vocabulary
    vocab_file = os.path.join(data_path, 'vocab.pkl')
    with open(vocab_file, 'rb') as f:
        vocab = pickle.load(f)
    
    # Convert training data to token presence format
    train_tokens = []
    tokens_mat = scipy.io.loadmat(os.path.join(data_path, 'bow_train_tokens.mat'))['tokens'].squeeze()
    for i in range(len(tokens_mat)):
        if tokens_mat[i].size == 0:
            train_tokens.append([])
        elif tokens_mat[i].ndim == 0:  # Scalar case
            train_tokens.append([int(tokens_mat[i])])
        else:  # Array case
            train_tokens.append([int(x) for x in tokens_mat[i].flatten()])
    # Get topic-word distributions
    with torch.no_grad():
        alpha = model.mu_q_alpha.to(device)
        beta = model.get_beta(alpha)  # Shape: (num_times, num_topics, vocab_size)
        beta = beta.cpu().numpy()
    
    # Calculate NPMI for each time slice
    NPMI_all = []
    cnt_all = []
    num_times = beta.shape[0]
    
    for tt in range(num_times):
        beta_tt = beta[tt]  # Shape: (num_topics, vocab_size)
        npmi, cnt = get_npmi(beta_tt, train_tokens, vocab, top_n)
        NPMI_all.append(npmi)
        cnt_all.append(cnt)
        print(f'Time {tt} - Avg NPMI: {np.mean(npmi):.4f}')
    
    return NPMI_all, cnt_all
    


def get_npmi(beta, data, vocab, top_n=10):
    """
    Calculate Normalized Pointwise Mutual Information (NPMI) for topics
    
    Args:
        beta: Topic-word distribution (num_topics x vocab_size)
        data: List of documents, each document is a list of word indices
        vocab: List of vocabulary words
        top_n: Number of top words to consider per topic
    
    Returns:
        npmi_scores: List of NPMI scores for each topic
        npmi_counts: List of pair counts for each topic
    """
    num_topics = beta.shape[0]
    D = len(data)  # Total number of documents
    npmi_scores = []
    npmi_counts = []
    # Precompute document frequencies for efficiency
    doc_freq = defaultdict(int)
    co_doc_freq = defaultdict(int)
    # Count document frequencies for all words
    for doc in data:
        unique_words = set(doc)
        for word in unique_words:
            doc_freq[word] += 1
        # Only count co-occurrence for words that appear in topics
        for i, word_i in enumerate(unique_words):
            for j, word_j in enumerate(unique_words):
                if j > i:
                    co_doc_freq[(min(word_i, word_j), max(word_i, word_j))] += 1
    # Calculate NPMI for each topic
    for k in range(num_topics):
        # Get top n words for the topic
        top_words = list(beta[k].argsort()[-top_n:][::-1])
        topic_npmi = 0.0
        pair_count = 0
        # Calculate NPMI for all word pairs
        for i in range(len(top_words)):
            for j in range(i+1, len(top_words)):
                word_i = top_words[i]
                word_j = top_words[j]
                # Get frequencies
                D_wi = doc_freq.get(word_i, 0)
                D_wj = doc_freq.get(word_j, 0)
                # Get co-occurrence frequency
                key = (min(word_i, word_j), max(word_i, word_j))
                D_wi_wj = co_doc_freq.get(key, 0)
                # Avoid division by zero
                if D_wi == 0 or D_wj == 0 or D_wi_wj == 0:
                    npmi_ij = -1.0  # Default value for non-cooccurring pairs
                else:
                    # Calculate Pointwise Mutual Information (PMI)
                    p_wi = D_wi / D
                    p_wj = D_wj / D
                    p_wi_wj = D_wi_wj / D
                    
                    pmi = np.log(p_wi_wj) - np.log(p_wi) - np.log(p_wj)
                    
                    # Normalize PMI to get NPMI
                    npmi_ij = pmi / (-np.log(p_wi_wj))
                
                topic_npmi += npmi_ij
                pair_count += 1
        if pair_count > 0:
            topic_npmi /= pair_count  # Average over pairs
        npmi_scores.append(topic_npmi)
        npmi_counts.append(pair_count)    
    return npmi_scores, npmi_counts


def get_topic_coherence(beta, data, vocab, top_n=20):
    """Calculate topic coherence for all topics"""
    D = len(data)  # Number of documents
    TC = []         # Topic coherence scores
    num_topics = beta.shape[0]
    total_count = 0
    for k in range(num_topics):
        # Get top 10 words for the topic
        top_10 = list(beta[k].argsort()[-(1+top_n):][::-1])
        top_words = [vocab[a] for a in top_10]
        TC_k = 0
        counter = 0
        for i in range(len(top_10)):
            word_i = top_10[i]
            D_wi = get_document_frequency(data, word_i)
            for j in range(i+1, len(top_10)):
                word_j = top_10[j]
                D_wj = get_document_frequency(data, word_j)
                D_wi_wj = get_document_frequency(data, word_i, word_j)
                
                # Avoid division by zero
                if D_wi_wj == 0:
                    f_wi_wj = -1
                else:
                    f_wi_wj = -1 + (np.log(D_wi) + np.log(D_wj) - 2.0 * np.log(D)) / (np.log(D_wi_wj) - np.log(D))
                
                TC_k += f_wi_wj
                counter += 1
        TC.append(TC_k)
    return TC, counter


def calculate_topic_coherence(model, data_path, device, top_n=20):
    """Calculate topic coherence for all time slices"""
    # Load training data
    train_data = load_split_data(data_path, 'train')
    # Load vocabulary
    vocab_file = os.path.join(data_path, 'vocab.pkl')
    with open(vocab_file, 'rb') as f:
        vocab = pickle.load(f)
    # Convert training data to token presence format
    train_tokens = []
    tokens_mat = scipy.io.loadmat(os.path.join(data_path, 'bow_train_tokens.mat'))['tokens'].squeeze()
    for i in range(len(tokens_mat)):
        if tokens_mat[i].size == 0:
            train_tokens.append([])
        elif tokens_mat[i].ndim == 0:  # Scalar case
            train_tokens.append([int(tokens_mat[i])])
        else:  # Array case
            train_tokens.append([int(x) for x in tokens_mat[i].flatten()])
    # Get topic-word distributions
    with torch.no_grad():
        alpha = model.mu_q_alpha.to(device)
        beta = model.get_beta(alpha)  # Shape: (num_times, num_topics, vocab_size)
        beta = beta.cpu().numpy()
    # Calculate coherence for each time slice
    TC_all = []
    cnt_all = []
    num_topic = beta.shape[0]    
    for tt in range(num_topic):
        beta_tt = beta[tt]  # Shape: (num_topics, vocab_size)
        tc, cnt = get_topic_coherence(beta_tt, train_tokens, vocab, top_n=top_n)
        TC_all.append(tc)
        cnt_all.append(cnt)
        print(f'Topic {tt} - Avg Coherence: {np.mean(tc):.4f}')
    return TC_all, cnt_all


# def get_topic_coherence(beta, data, vocab):
#     D = len(data) ## number of docs...data is list of documents
#     print('D: ', D)
#     TC = []
#     num_topics = len(beta)
#     for k in range(num_topics):
#         print('k: {}/{}'.format(k, num_topics))
#         top_10 = list(beta[k].argsort()[-11:][::-1])
#         top_words = [vocab[a] for a in top_10]
#         TC_k = 0
#         counter = 0
#         for i, word in enumerate(top_10):
#             # get D(w_i)
#             D_wi = get_document_frequency(data, word)
#             j = i + 1
#             tmp = 0
#             while j < len(top_10) and j > i:
#                 # get D(w_j) and D(w_i, w_j)
#                 D_wj, D_wi_wj = get_document_frequency(data, word, top_10[j])
#                 # get f(w_i, w_j)
#                 if D_wi_wj == 0:
#                     f_wi_wj = -1
#                 else:
#                     f_wi_wj = -1 + ( np.log(D_wi) + np.log(D_wj)  - 2.0 * np.log(D) ) / ( np.log(D_wi_wj) - np.log(D) )
#                 # update tmp: 
#                 tmp += f_wi_wj
#                 j += 1
#                 counter += 1
#             # update TC_k
#             TC_k += tmp 
#         TC.append(TC_k)
#     print('counter: ', counter)
#     print('num topics: ', len(TC))
#     #TC = np.mean(TC) / counter
#     print('Topic Coherence is: {}'.format(TC))
#     return TC, counter


# --- Main Execution ---
if __name__ == "__main__":
    # Step 1: Load and combine data
    df = load_and_combine_data()
    
    # Step 2: Preprocess and prepare DETM inputs
    data_path, vocab_size, num_times = prepare_detm_data(
        df, 
        time_col='year',
        text_col='abstract'
    )

    # Step 3: Train model
    model = train_detm(
        data_path=data_path,
        num_topics=8,
        num_times=num_times,
        vocab_size=vocab_size,
        device="cpu",
        epochs=20
    )

    TC_all, cnt_all = calculate_topic_coherence(model, data_path, "cpu")
    print(TC_all)
    NPMI_all, npmi_counts = calculate_topic_npmi(model, data_path, "cpu", top_n=20)
    print(NPMI_all)
    # Load vocabulary
    vocab_file = os.path.join(data_path, 'vocab.pkl')
    with open(vocab_file, 'rb') as f:
        vocab = pickle.load(f)

    diversity_scores, avg_diversity = calculate_topic_diversity(model, vocab)
    print(diversity_scores)