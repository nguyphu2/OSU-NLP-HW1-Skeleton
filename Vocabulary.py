from collections import Counter 
from re import sub, compile
import matplotlib.pyplot as plt
import numpy as np
from nltk.stem import WordNetLemmatizer as wnl
from nltk import word_tokenize


class UnimplementedFunctionError(Exception):
	pass

class Vocabulary:

	def __init__(self, corpus):

		self.word2idx, self.idx2word, self.freq = self.build_vocab(corpus)
		self.size = len(self.word2idx)

	def most_common(self, k):
		freq = sorted(self.freq.items(), key=lambda x: x[1], reverse=True)
		return [t for t,f in freq[:k]]


	def text2idx(self, text):
		tokens = self.tokenize(text)
		return [self.word2idx[t] if t in self.word2idx.keys() else self.word2idx['UNK'] for t in tokens]

	def idx2text(self, idxs):
		return [self.idx2word[i] if i in self.idx2word.keys() else 'UNK' for i in idxs]


	###########################
	## TASK 1.1           	 ##
	###########################
	def tokenize(self, text):
		"""
	    
	    tokenize takes in a string of text and returns an array of strings splitting the text into discrete tokens.

	    :params: 
	    - text: a string to be tokenize, e.g. "The blue dog jumped, but not high."

	    :returns:
	    - tokens: a list of strings derived from the text, e.g. ["the", "blue", "dog", "jumped", "but", "not", "high"] for word-level tokenization
	    
	    """ 
		
		
		words = word_tokenize(text.lower())

		lemm = [wnl().lemmatize(w) for w in words if w.isalpha()]

		return lemm
	



	###########################
	## TASK 1.2            	 ##
	###########################
	def build_vocab(self,corpus):
		"""
	    
	    build_vocab takes in list of strings corresponding to a text corpus, tokenizes the strings, and builds a finite vocabulary

	    :params:
	    - corpus: a list string to build a vocabulary over

	    :returns: 
	    - word2idx: a dictionary mapping token strings to their numerical index in the dictionary e.g. { "dog": 0, "but":1, ..., "UNK":129}
	    - idx2word: the inverse of word2idx mapping an index in the vocabulary to its word e.g. {0: "dog", 1:"but", ..., 129:"UNK"}
	    - freq: a dictionary of words and frequency counts over the corpus (including words not in the dictionary), e.g. {"dog":102, "the": 18023, ...}

	    """ 
     
		
		tokens = []
		for s in corpus:
			tokens.extend(self.tokenize(s))
		
		freq = Counter(tokens)
  
		# Only containing words that appear 40+ times
		freq_cutoff = {word: count for word, count in freq.items() if count >= 40}
  
  
		vocab = list(freq_cutoff.keys()) 
		vocab.append("UNK")
		word2idx = {word:idx for idx, word in enumerate(vocab)}
		idx2word = {idx: word for idx, word in enumerate(vocab)}
		

		return word2idx, idx2word, freq


	###########################
	## TASK 1.3              ##
	###########################
	def make_vocab_charts(self):
		"""
	    
	    make_vocab_charts plots word frequency and cumulative coverage charts for this vocabulary. See handout for more details

	    
	    """ 

		sorted_freq = sorted(self.freq.values(), reverse = True)
  
		plt.figure()
		plt.plot(sorted_freq)
		plt.title("Token Freq Dist.")
		plt.xlabel("Token Sorted By Frequency")
		plt.ylabel("Token Freq")
		plt.yscale('log')
		plt.savefig('tokenfrqdist.png')
		plt.close()
  
  
  
		total_tokens = sum(sorted_freq)
		cummulative = np.cumsum(sorted_freq)

		total_tokens = sum(sorted_freq)
		cumulative = np.cumsum(sorted_freq)
		fraction = cumulative / total_tokens

		plt.figure()
		plt.plot(fraction)
		plt.title("Cumulative Fraction Covered")
		plt.xlabel("Top K Tokens")
		plt.ylabel("Fraction Covered")
		plt.savefig("cumulative_coverage.png")
		plt.close()

	
	    # REMOVE THIS ONCE YOU IMPLEMENT THIS FUNCTION
		#raise UnimplementedFunctionError("You have not yet implemented make_vocab_charts.")


if __name__ == "__main__":
    instance = Vocabulary("Threatening legal action, ESPN-Star Sports today a a a a a demanded demanded a  quot;public apology quot; from Zee Telefilms chief Subhash Chandra, for his remarks alleging collusion between the BCCI and the sports broadcaster.")
    
