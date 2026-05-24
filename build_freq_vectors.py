
from datasets import load_dataset
from Vocabulary import Vocabulary
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
from sklearn.utils.extmath import randomized_svd
import logging
import itertools
from sklearn.manifold import TSNE
import math

import random
random.seed(42)
np.random.seed(42)


window = 5

logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S')

class UnimplementedFunctionError(Exception):
	pass


###########################
## TASK 2.2              ##
###########################

def compute_cooccurrence_matrix(corpus, vocab):
	"""
	    
	    compute_cooccurrence_matrix takes in list of strings corresponding to a text corpus and a vocabulary of size N and returns 
	    an N x N count matrix as described in the handout. It is up to the student to define the context of a word

	    :params:
	    - corpus: a list strings corresponding to a text corpus
	    - vocab: a Vocabulary object derived from the corpus with N words

	    :returns: 
	    - C: a N x N matrix where the i,j'th entry is the co-occurrence frequency from the corpus between token i and j in the vocabulary

	    """ 
	N = len(vocab.word2idx)
 
	
	matrix = [[0 for _ in range(N)] for _ in range(N)]
 
	for text in corpus:
		tokens = vocab.tokenize(text)

		for i, word in enumerate(tokens):
			if word not in vocab.word2idx:
				continue	

			center_i = vocab.word2idx[word]
   
			for j in range(max(0,i-window), min(len(tokens), i + window + 1)):
				if i == j :
					continue
				
				k_word = tokens[j]

				if k_word not in vocab.word2idx:
					continue
				
				context_i = vocab.word2idx[k_word]
    
				matrix[center_i][context_i] += 1
	return matrix
    
	
	

###########################
## TASK 2.3              ##
###########################

def compute_ppmi_matrix(corpus, vocab):
	"""
	    
	    compute_ppmi_matrix takes in list of strings corresponding to a text corpus and a vocabulary of size N and returns 
	    an N x N positive pointwise mutual information matrix as described in the handout. Use the compute_cooccurrence_matrix function. 

	    :params:
	    - corpus: a list strings corresponding to a text corpus
	    - vocab: a Vocabulary object derived from the corpus with N words

	    :returns: 
	    - PPMI: a N x N matrix where the i,j'th entry is the estimated PPMI from the corpus between token i and j in the vocabulary

	    """ 


	matrix = compute_cooccurrence_matrix(corpus, vocab)
	
	
	rows, cols = len(matrix), len(matrix[0])
 
	ppmi = [[0 for _ in range(cols)] for _ in range(rows) ]
	
	total = sum(sum(row) for row in matrix)
 
	row_sum = [sum(row) for row in matrix]
	col_sum = [sum(matrix[i][j] for i in range(rows)) for j in range(cols)]
	
 
	for r in range(rows):
		for c in range(cols):
			if matrix[r][c] == 0:
				continue
			
			numerator = matrix[r][c] / total
			denominator = (row_sum[r]/total) * (col_sum[c]/total)
			pmi = math.log(numerator/denominator)
			ppmi[r][c] = max(0, pmi)
	
 
	return ppmi

 
			

################################################################################################
# Main Skeleton Code Driver
################################################################################################
def main_freq():

	logging.info("Loading dataset")
	dataset = load_dataset("ag_news")
	dataset_text =  [r['text'] for r in dataset['train']]
	dataset_labels = [r['label'] for r in dataset['train']]
	

	logging.info("Building vocabulary")
	vocab = Vocabulary(dataset_text)
	vocab.make_vocab_charts()
	plt.close()
	plt.pause(0.01)


	logging.info("Computing PPMI matrix")
	PPMI = compute_ppmi_matrix( [doc['text'] for doc in dataset['train']], vocab)


	logging.info("Performing Truncated SVD to reduce dimensionality")
	word_vectors = dim_reduce(PPMI)


	logging.info("Preparing T-SNE plot")
	plot_word_vectors_tsne(word_vectors, vocab)


def dim_reduce(PPMI, k=16):
	U, Sigma, VT = randomized_svd(PPMI, n_components=k, n_iter=10, random_state=42)
	SqrtSigma = np.sqrt(Sigma)[np.newaxis,:]

	U = U*SqrtSigma
	V = VT.T*SqrtSigma

	word_vectors = np.concatenate( (U, V), axis=1) 
	word_vectors = word_vectors / np.linalg.norm(word_vectors, axis=1)[:,np.newaxis]

	return word_vectors


def plot_word_vectors_tsne(word_vectors, vocab, perp=50, title="wordvecs.pdf"):
    top_word_idx = vocab.text2idx(" ".join(vocab.most_common(1000)))
    top_vectors = word_vectors[top_word_idx, :]  # subset first
    
    coords = TSNE(metric="cosine", perplexity=perp, random_state=42).fit_transform(top_vectors)
    
    plt.figure(figsize=(10,10))
    plt.cla()
    plt.plot(coords[:,0], coords[:,1], 'o', markerfacecolor='none', markeredgecolor='k', alpha=0.5, markersize=3)

    for i, word_idx in enumerate(tqdm(top_word_idx)):
        plt.annotate(vocab.idx2text([word_idx])[0],
            xy=(coords[i,0], coords[i,1]),
            xytext=(5, 2),
            textcoords='offset points',
            ha='right',
            va='bottom',
            fontsize=3)
    plt.savefig(title)



if __name__ == "__main__":
    main_freq()

