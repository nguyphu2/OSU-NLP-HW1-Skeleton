
from datasets import load_dataset
from datasets.info import json
from Vocabulary import Vocabulary
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
import logging
import itertools
from tqdm import tqdm
from sklearn.manifold import TSNE
from build_freq_vectors import compute_cooccurrence_matrix,plot_word_vectors_tsne

import random
random.seed(42)
np.random.seed(42)

logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S',
    force=True)

class StudentError(Exception):
	pass
	

################################################################################################
# Main Skeleton Code Driver
################################################################################################
def main_glove():

	logging.info("Loading dataset")
	dataset = load_dataset("ag_news")
	dataset_text =  [r['text'] for r in dataset['train']]
	dataset_labels = [r['label'] for r in dataset['train']]


	logging.info("Building vocabulary")
	vocab = Vocabulary(dataset_text)
	print(vocab.size)
	plt.close()
	plt.pause(0.01)


	logging.info("Computing count matrix")
	C = compute_cooccurrence_matrix( [doc['text'] for doc in dataset['train']], vocab)
	C = np.array(C)
	logC = np.log(C)
	########################################################################
	# Hyperparmeters and Optimization Variables
	########################################################################

	d = 64				# dimensionality of the vectors
	B = 2048			# batch size (in number of word pairs)
	maxEpoch = 10		# maximum number of epochs
	learningRate = 0.01	# learning rate / step size for SGD
	clip = 50			# gradient clip value 
	m = 0.9				# momentum parameter

	# Initialize word vectors randomly
	wordvecs = np.random.randn(vocab.size, d)
	contextvecs = np.random.randn(vocab.size, d)
	
	# Initalize biases to approximate occurence frequency
	wordbiases = np.log(np.mean(C, axis=1)+1e-5)[:, np.newaxis]
	contextbiases = np.log(np.mean(C, axis=0)+1e-5)[:,np.newaxis]
	
	# Create empty variables to store gradients for adagrad
	wordvecs_momentum = np.ones((vocab.size, d))
	contextvecs_momentum = np.ones((vocab.size, d))
	wordbiases_momentum = np.ones((vocab.size, 1))
	contextbiases_momentum = np.ones((vocab.size, 1))

	# Get all non-zero word-pair co-occurences
	idx = np.vstack(np.nonzero(C)).T
	shuf = list(range(idx.shape[0]))
	logging.info("{} non-zero entries in the count matrix".format(idx.shape[0]))
	

	logging.info("Starting GloVe optimization")
	for epoch in range(maxEpoch):
		
		# Shuffle order that word-pair will be seen
		np.random.shuffle(shuf)

		# Start an epoch
		logging.info("Epoch {} / {}: learning rate = {}".format(epoch+1,maxEpoch, learningRate))
		loss = 0

		# for each batch
		pbar = tqdm(range(idx.shape[0]//B+1), desc=f"Epoch {epoch+1}")
		for b in pbar:
			
			# Get indexes for word-pairs in the batch
			shuf_idx = shuf[b*B:min((b+1)*B, idx.shape[0])]
			bSize = min((b+1)*B, idx.shape[0])-b*B
			i = idx[shuf_idx, 0]
			j = idx[shuf_idx, 1]

			# Get word and context vectors for pairs in the batch
			w_batch = wordvecs[i, :]  # word vector
			c_batch = contextvecs[j, :] # context vector

			# Compute f(C_i,j) for i,j pairs in batch (Bx1 dimensional vector)
			fval = (np.minimum(1, C[i, j]/100)**0.75)[:,np.newaxis]
			assert fval.shape == (bSize,1), "Incorrect dimension for the vector of weights, should be (batch_size x 1)"

			# Compute error term as (w_i^T c_j + b_i + b_i - log(C_ij)) for each i,j pair in the batch. (Bx1 dimensional vector)
			error = (np.sum(np.multiply(w_batch, c_batch), axis=1)[:,np.newaxis] + wordbiases[i] + contextbiases[j] - logC[i,j][:,np.newaxis])
			assert error.shape == (bSize,1), "Incorrect dimension for the vector of errors, should be (batch_size x 1)"

			# Combine the overall objective loss
			loss = np.sum(fval*np.square(error))
			pbar.set_postfix(loss=loss/B)

			########################################################################
			# Task 3.2
			########################################################################



			# write expressions using numpy to implement the gradients you derive in 3.1. 
			wordvecs_grad = 2 * fval * error * c_batch	# 2 * (Bx1) * (Bx1) * (Bxd)
			wordbiases_grad = 2 * fval * error 
			contextvecs_grad = 2 * fval * error * w_batch
			contextbiases_grad = 2 * fval * error 

			########################################################################
	

			assert wordvecs_grad.shape == (bSize,d), "Incorrect dimension, should be (batch_size x d)"
			assert contextvecs_grad.shape == (bSize,d), "Incorrect dimension, should be (batch_size x d)"
			assert wordbiases_grad.shape == (bSize,1), "Incorrect dimension, should be (batch_size x 1)"
			assert contextbiases_grad.shape == (bSize,1), "Incorrect dimension, should be (batch_size x 1)"


			unique_i = np.unique(i)
			unique_j = np.unique(j)

			# Decay once per unique index
			wordvecs_momentum[unique_i] *= m
			contextvecs_momentum[unique_j] *= m
			wordbiases_momentum[unique_i] *= m
			contextbiases_momentum[unique_j] *= m

			# Accumulate gradients directly into momentum
			np.add.at(wordvecs_momentum, i, (1-m) * wordvecs_grad)
			np.add.at(contextvecs_momentum, j, (1-m) * contextvecs_grad)
			np.add.at(wordbiases_momentum, i, (1-m) * wordbiases_grad)
			np.add.at(contextbiases_momentum, j, (1-m) * contextbiases_grad)

			# Update
			wordvecs[unique_i] -= np.clip(learningRate * wordvecs_momentum[unique_i], -clip, clip)
			contextvecs[unique_j] -= np.clip(learningRate * contextvecs_momentum[unique_j], -clip, clip)
			wordbiases[unique_i] -= np.clip(learningRate * wordbiases_momentum[unique_i], -clip, clip)
			contextbiases[unique_j] -= np.clip(learningRate * contextbiases_momentum[unique_j], -clip, clip)

		learningRate *= 0.9
			
	final_vectors = wordvecs + contextvecs
	final_vectors = final_vectors / np.linalg.norm(final_vectors, axis=1, keepdims=True)

	logging.info("Building TSNE plot")
	plot_word_vectors_tsne(final_vectors, vocab, perp=50, title="glove.pdf")


if __name__ == "__main__":
    main_glove()

