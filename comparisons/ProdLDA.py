"""
ProdLDA Implementation for CDTM Comparison

This script implements ProdLDA (Product of Experts LDA) for comparison with CDTM.
The implementation is adapted from the official ProdLDA code.

SETUP INSTRUCTIONS:
1. Download the official ProdLDA code from:
   https://github.com/akashgit/autoencoding_vi_for_topic_models
2. Extract the downloaded folder and rename it to 'autoencoding_vi_for_topic_models'
3. Place it in the comparisons/ directory
4. Install required dependencies:
   pip install torch torchvision torchaudio gensim scikit-learn

The autoencoding_vi_for_topic_models folder contains the core ProdLDA implementation
and is excluded from git tracking due to its size.
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Suppress tokenizer warnings

import argparse
import re
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from itertools import combinations
from sklearn.feature_extraction.text import CountVectorizer
from gensim.models.coherencemodel import CoherenceModel
from gensim import corpora

# Set seeds for reproducibility
SEED = 0
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

# Parse command line arguments
parser = argparse.ArgumentParser(description='ProdLDA with tunable parameters')
parser.add_argument('--num_topics', type=int, default=8, help='Number of topics')
parser.add_argument('--hidden_dim_1', type=int, default=50, help='First hidden layer dimension')
parser.add_argument('--hidden_dim_2', type=int, default=50, help='Second hidden layer dimension')
parser.add_argument('--batch_size', type=int, default=200, help='Batch size')
parser.add_argument('--learning_rate', type=float, default=0.002, help='Learning rate')
parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
parser.add_argument('--vocab_size', type=int, default=10000, help='Vocabulary size')
parser.add_argument('--seed', type=int, default=1, help='Random seed for reproducibility')
args = parser.parse_args()

# Update seed if provided via command line
SEED = args.seed
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class ProdLDA(nn.Module):
    """
    ProdLDA Variational Autoencoder implementation based on ICLR 2017 paper.
    """
    
    def __init__(self, vocab_size, num_topics, hidden_dim_1, hidden_dim_2):
        super(ProdLDA, self).__init__()
        
        self.vocab_size = vocab_size
        self.num_topics = num_topics
        self.hidden_dim_1 = hidden_dim_1
        self.hidden_dim_2 = hidden_dim_2
        
        # Encoder (Recognition Network)
        self.encoder = nn.Sequential(
            nn.Linear(vocab_size, hidden_dim_1),
            nn.Softplus(),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.Softplus(),
            nn.Dropout(0.4)
        )
        
        # Mean and log variance for latent variables
        self.fc_mean = nn.Linear(hidden_dim_2, num_topics)
        self.fc_logvar = nn.Linear(hidden_dim_2, num_topics)
        
        # Decoder (Generative Network)
        self.decoder = nn.Linear(num_topics, vocab_size)
        
        # Initialize weights
        self._init_weights()
        
        # Dirichlet prior parameters (alpha = 1 for all topics)
        self.register_buffer('alpha', torch.ones(num_topics))
    
    def _init_weights(self):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        # Special initialization for decoder to encourage topic diversity
        with torch.no_grad():
            # Initialize decoder weights with larger random values to encourage diversity
            nn.init.normal_(self.decoder.weight, mean=0.0, std=1.0)
            print(f"Decoder weight shape: {self.decoder.weight.shape}")
            
            # Add strong topic-specific bias to force different topics
            for topic_id in range(self.num_topics):
                # Give each topic a strong preference for different word regions
                start_idx = (topic_id * self.vocab_size) // self.num_topics
                end_idx = ((topic_id + 1) * self.vocab_size) // self.num_topics
                # Much stronger bias to force topic specialization
                # Weight shape is [vocab_size, num_topics], so we need [start_idx:end_idx, topic_id]
                self.decoder.weight[start_idx:end_idx, topic_id] += 2.0
                
                # Also add some random specialization to other words
                for _ in range(5):  # Add 5 random word preferences per topic
                    random_word_idx = torch.randint(0, self.vocab_size, (1,)).item()
                    # Weight shape is [vocab_size, num_topics], so we need [random_word_idx, topic_id]
                    self.decoder.weight[random_word_idx, topic_id] += 1.5
        
    def encode(self, x):
        """Encode input to latent space parameters."""
        h = self.encoder(x)
        mean = self.fc_mean(h)
        logvar = self.fc_logvar(h)
        return mean, logvar
    
    def reparameterize(self, mean, logvar):
        """Reparameterization trick for sampling."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std
    
    def decode(self, z, temperature=1.0):
        """Decode latent variables to reconstruction."""
        # Apply softmax to get topic proportions
        theta = F.softmax(z / temperature, dim=-1)
        # Generate word probabilities - use log_softmax for numerical stability
        logits = self.decoder(theta)
        return F.softmax(logits / temperature, dim=-1)
    
    def forward(self, x):
        """Forward pass through the VAE."""
        mean, logvar = self.encode(x)
        z = self.reparameterize(mean, logvar)
        recon = self.decode(z)
        return recon, mean, logvar
    
    def get_beta(self, temperature=0.1):
        """Get topic-word distribution (beta matrix)."""
        with torch.no_grad():
            # Create identity matrix for each topic
            device = next(self.parameters()).device
            topic_vectors = torch.eye(self.num_topics).to(device)
            
            # Decode each topic vector to get word probabilities with lower temperature
            word_probs = self.decode(topic_vectors, temperature=temperature)
            return word_probs.cpu().numpy()
    
    def get_topic(self, topic_id, vocab, top_n=10):
        """Get top words for a specific topic."""
        beta = self.get_beta()
        if topic_id >= beta.shape[0]:
            return []
        
        topic_dist = beta[topic_id]
        top_indices = topic_dist.argsort()[-top_n:][::-1]
        
        topic_words = []
        for idx in top_indices:
            if idx < len(vocab):
                word = vocab[idx]
                if word and word.strip() and word != 'na' and len(word) > 1:
                    topic_words.append((word, topic_dist[idx]))
        
        return topic_words
    
    def get_topic_from_latent(self, topic_id, vocab, top_n=10, temperature=0.1):
        """Get top words for a specific topic using latent space."""
        with torch.no_grad():
            # Create a one-hot vector for the topic
            topic_vector = torch.zeros(1, self.num_topics)
            topic_vector[0, topic_id] = 1.0
            topic_vector = topic_vector.to(next(self.parameters()).device)
            
            # Decode to get word probabilities with lower temperature
            word_probs = self.decode(topic_vector, temperature=temperature)
            word_probs = word_probs.cpu().numpy()[0]
            
            # Get top words
            top_indices = word_probs.argsort()[-top_n:][::-1]
            
            topic_words = []
            for idx in top_indices:
                if idx < len(vocab):
                    word = vocab[idx]
                    if word and word.strip() and word != 'na' and len(word) > 1:
                        topic_words.append((word, word_probs[idx]))
            
            return topic_words

def dirichlet_kl_divergence(alpha, mean, logvar):
    """Compute KL divergence between approximate posterior and Dirichlet prior."""
    # Laplace approximation to Dirichlet KL divergence
    # Based on the original paper's implementation
    
    # Convert logvar to variance
    var = torch.exp(logvar)
    
    # KL divergence components
    kl1 = torch.sum(var / alpha, dim=-1)
    kl2 = torch.sum((mean - torch.log(alpha)) / alpha, dim=-1)
    kl3 = torch.sum(torch.log(alpha), dim=-1) - torch.sum(logvar, dim=-1)
    kl4 = -alpha.shape[-1]
    
    kl_div = 0.5 * (kl1 + kl2 + kl3 + kl4)
    return kl_div

def gaussian_kl_divergence(mean, logvar):
    """Compute KL divergence between approximate posterior and standard Gaussian prior."""
    # Standard Gaussian KL divergence for comparison
    kl_div = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp(), dim=-1)
    return kl_div

def train_prodlda(model, train_loader, epochs, learning_rate, device):
    """Train the ProdLDA model."""
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, betas=(0.99, 0.999))
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (data, _) in enumerate(train_loader):
            data = data.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            recon, mean, logvar = model(data)
            
            # Reconstruction loss (negative log-likelihood)
            recon_loss = -torch.sum(data * torch.log(recon + 1e-10), dim=-1)
            recon_loss = torch.mean(recon_loss)
            
            # KL divergence loss (using standard Gaussian prior for better training)
            kl_loss = torch.mean(gaussian_kl_divergence(mean, logvar))
            
            # Add regularization to encourage topic diversity
            # Compute topic diversity loss based on decoder weights
            decoder_weights = model.decoder.weight  # [vocab_size, num_topics]
            topic_similarity = torch.mm(decoder_weights.t(), decoder_weights)  # [num_topics, num_topics]
            # Penalize high similarity between topics
            diversity_loss = torch.mean(torch.triu(topic_similarity, diagonal=1) ** 2)
            
            # Additional diversity loss: penalize topics having same top words
            # Get top word indices for each topic
            top_word_indices = torch.topk(decoder_weights, k=5, dim=0)[1]  # [5, num_topics]
            # Compute pairwise overlap between top words
            overlap_loss = 0.0
            for i in range(model.num_topics):
                for j in range(i+1, model.num_topics):
                    # Count overlapping top words between topic i and j
                    overlap = torch.sum(torch.isin(top_word_indices[:, i], top_word_indices[:, j])).float()
                    overlap_loss += overlap / 5.0  # Normalize by number of top words
            
            diversity_loss += overlap_loss
            
            # Total loss with much stronger diversity regularization
            loss = recon_loss + kl_loss + 1.0 * diversity_loss
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        
        if epoch % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}, Recon: {recon_loss.item():.6f}, KL: {kl_loss.item():.6f}, Div: {diversity_loss.item():.6f}")
    
    return model

# Load data
print("Loading data...")
data1 = pd.read_csv("../data_cut_conf_filtered_by_bert.csv")
data2 = pd.read_csv("../data_cut_journal.csv")
data = pd.concat([data1, data2], ignore_index=True)

abstract = data.abstract.to_list()
year = data.year.to_list()

print(f"Loaded {len(abstract)} documents")

# Preprocess data using CountVectorizer
print("Preprocessing data...")
vectorizer = CountVectorizer(
    max_features=args.vocab_size,
    stop_words='english',
    lowercase=True,
    token_pattern=r'\b[a-zA-Z][a-zA-Z0-9]*\b'
)

# Fit and transform documents
bow_matrix = vectorizer.fit_transform(abstract)
vocab = vectorizer.get_feature_names_out()

print(f"Vocabulary size: {len(vocab)}")
print(f"Document-term matrix shape: {bow_matrix.shape}")

# Convert to PyTorch tensors
bow_tensor = torch.FloatTensor(bow_matrix.toarray())
dataset = TensorDataset(bow_tensor, torch.zeros(len(bow_tensor)))  # Dummy labels
train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

# Initialize model
print("Initializing ProdLDA model...")
model = ProdLDA(
    vocab_size=len(vocab),
    num_topics=args.num_topics,
    hidden_dim_1=args.hidden_dim_1,
    hidden_dim_2=args.hidden_dim_2
).to(device)

print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Train model
print("Training ProdLDA model...")
model = train_prodlda(model, train_loader, args.epochs, args.learning_rate, device)

# Get topic assignments and distributions
print("Computing topic assignments...")
model.eval()
topic_assignments = []
topic_distributions = []

with torch.no_grad():
    for data, _ in train_loader:
        data = data.to(device)
        recon, mean, logvar = model(data)
        
        # Get topic proportions (softmax of latent variables)
        theta = F.softmax(mean, dim=-1)
        topic_distributions.append(theta.cpu().numpy())
        
        # Get hard topic assignments
        assignments = torch.argmax(theta, dim=-1)
        topic_assignments.extend(assignments.cpu().numpy())

topic_assignments = np.array(topic_assignments)
topic_distributions = np.vstack(topic_distributions)

# Ensure we have the right number of assignments
if len(topic_assignments) != len(abstract):
    print(f"Warning: Expected {len(abstract)} assignments, got {len(topic_assignments)}")
    # If we have fewer assignments, pad with the last topic
    if len(topic_assignments) < len(abstract):
        last_assignment = topic_assignments[-1] if len(topic_assignments) > 0 else 0
        topic_assignments = np.concatenate([topic_assignments, 
                                          np.full(len(abstract) - len(topic_assignments), last_assignment)])
    else:
        topic_assignments = topic_assignments[:len(abstract)]

# Print essential topic information
print("="*60)
print("PRODLDA RESULTS")
print("="*60)
print(f"Parameters: num_topics={args.num_topics}, hidden_dims=({args.hidden_dim_1},{args.hidden_dim_2})")
print(f"Training: batch_size={args.batch_size}, learning_rate={args.learning_rate}, epochs={args.epochs}")
print(f"Random seed: {SEED}")
print()
print(f"Total documents: {len(abstract):,}")
print(f"Number of topics: {args.num_topics}")
print()

# Topic distribution
topic_counts = pd.Series(topic_assignments).value_counts().sort_index()
print("Topic Distribution:")
for topic_id, count in topic_counts.items():
    print(f"  Topic {topic_id}: {count:,} documents ({count/len(topic_assignments)*100:.1f}%)")
print()

# Debug: Print beta matrix to see topic-word distributions
print("Debug: Beta matrix (topic-word distributions):")
beta_matrix = model.get_beta()
print(f"Beta shape: {beta_matrix.shape}")
print("Top 5 words for each topic:")
for topic_id in range(min(3, args.num_topics)):  # Show first 3 topics for debugging
    topic_dist = beta_matrix[topic_id]
    top_indices = topic_dist.argsort()[-5:][::-1]
    top_words = [vocab[idx] for idx in top_indices]
    top_probs = [topic_dist[idx] for idx in top_indices]
    print(f"Topic {topic_id}: {list(zip(top_words, top_probs))}")
print()

# Top words for each topic
print("Top Words for Each Topic:")
print("-" * 40)
for topic_id in range(args.num_topics):
    topic_words = model.get_topic_from_latent(topic_id, vocab, top_n=5)
    if topic_words:
        top_words = [word for word, _ in topic_words[:5]]
        print(f"Topic {topic_id}: {', '.join(top_words)}")
print("="*60)

# Calculate evaluation metrics
def calculate_coherence_score_prodlda(model, vocab, bow_matrix, metric="u_mass"):
    """
    Calculate coherence score for ProdLDA model.
    """
    # Convert sparse matrix to list of token lists
    tokens = []
    for i in range(bow_matrix.shape[0]):
        doc_tokens = []
        for j in range(bow_matrix.shape[1]):
            if bow_matrix[i, j] > 0:
                # Add the word 'vocab[j]' bow_matrix[i, j] times
                doc_tokens.extend([vocab[j]] * int(bow_matrix[i, j]))
        tokens.append(doc_tokens)
    
    # Create dictionary and corpus
    dictionary = corpora.Dictionary(tokens)
    corpus = [dictionary.doc2bow(token) for token in tokens]
    
    # Get topic words from ProdLDA
    topic_words = []
    for topic_id in range(args.num_topics):
        topic_info = model.get_topic_from_latent(topic_id, vocab, top_n=10, temperature=0.1)
        if topic_info:
            # Filter out poor quality words
            topic_words_list = [word for word, _ in topic_info 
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

def calculate_diversity_jaccard_prodlda(model, vocab, n_words=200):
    """
    Calculate the refined diversity Jaccard-index for a ProdLDA model.
    
    Parameters:
    - model: A trained ProdLDA model.
    - vocab: Vocabulary list
    - n_words: Number of top words per topic to consider for diversity calculation.
    
    Returns:
    - Average Jaccard similarity between topics (as defined in original paper).
    """
    # Extract top n_words for each topic
    topic_words = []
    
    for topic_id in range(args.num_topics):
        topic_info = model.get_topic_from_latent(topic_id, vocab, top_n=n_words, temperature=0.1)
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

# Coherence scores
c_npmi_score = calculate_coherence_score_prodlda(model, vocab, bow_matrix, metric="c_npmi")
u_mass_score = calculate_coherence_score_prodlda(model, vocab, bow_matrix, metric="u_mass")
diversity_score = calculate_diversity_jaccard_prodlda(model, vocab)

print(f"Coherence Score (c_npmi): {c_npmi_score:.4f}")
print(f"Coherence Score (u_mass): {u_mass_score:.4f}")
print(f"Diversity Score (Jaccard): {diversity_score:.4f}")
print("="*60)
