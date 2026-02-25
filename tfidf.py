import re
import math
import os
from collections import Counter

#Read textfiles (doc1.txt, doc2.txt)
def read_textfiles(filename='tfidf_docs.txt'):
    with open(filename, 'r') as f:
        return [line.strip() for line in f if line.strip()]
    
#Read stopwords
def read_stopwords(filename='stopwords.txt'):
    """Read stopwords from file"""
    with open(filename, 'r') as f:
        return set(line.strip().lower() for line in f if line.strip())

#Part 1: Preprocessing
def clean(text):
    """
    Clean the text:
    - Remove non-word/whitespace characters
    - Remove extra whitespaces
    - Remove website links
    - Convert to lowercase
    The resulting document should only contain lowercase words seperated by a single whitespace
    """
    
    # Remove website links (http:// or https://)
    text = re.sub(r'https?://\S+', '', text)   

    # Remove non-word/whitespace characters (keep only letters, digits, underscores, and spaces)
    text = re.sub(r'[^\w\s]', '', text)

    # Remove extra whitespaces
    text = re.sub(r'\s+', ' ', text)
    
    # Convert to lowercase
    text = text.lower()
    
    return text.strip()

def remove_stopwords(words, stopwords):
    """Remove stopwords from list of words"""
    return [word for word in words if word not in stopwords]

def stemming(word):
    """
    Apply stemming rules:
    - Remove 'ing' suffix
    - Remove 'ly' suffix
    - Remove 'ment' suffix
    """
    if word.endswith('ing') and len(word) > 3:
        return word[:-3]
    elif word.endswith('ly') and len(word) > 2:
        return word[:-2]
    elif word.endswith('ment') and len(word) > 4:
        return word[:-4]
    return word

"""After performing #1, #2, and #3 above for each 
input document, write the modified data to another text file 
with the prefix "preproc_". For instance, if the input document 
is "doc1.txt", the output should be "preproc_doc1.txt"""

def newfile(filename, stopwords):
    """Complete preprocessing pipeline for a document"""
    # Read the document
    with open(filename, 'r', encoding='utf-8') as f:
        text = f.read()
    
    # Step 1: Clean text
    cleaned_text = clean(text)
    
    # Step 2: Split into words
    words = cleaned_text.split()
    
    # Step 3: Remove stopwords
    words = remove_stopwords(words, stopwords)
    
    # Step 4: Apply stemming
    words = [stemming(word) for word in words]
    
    # Remove empty strings
    words = [word for word in words if word]
    
    return words

#Part 2: Computing TF-IDF Scores
def calculate_tf(words):
    """b.Compute the Term Frequency (TF) of each distinct word (also called term) for each of the preprocessed documents"""
    word_count = Counter(words)
    total_words = len(words)
    
    tf_dict = {}
    for word, count in word_count.items():
        tf_dict[word] = count / total_words
    
    return tf_dict

def calculate_idf(all_documents):
    """c.Compute the Inverse Document Frequency (IDF) of each distinct word for each of the preprocessed documents."""
    total_docs = len(all_documents)
    word_doc_count = {}
    
    # Count in how many documents each word appears
    for doc_words in all_documents:
        unique_words = set(doc_words)
        for word in unique_words:
            word_doc_count[word] = word_doc_count.get(word, 0) + 1
    
    # Calculate IDF
    idf_dict = {}
    for word, doc_count in word_doc_count.items():
        idf_dict[word] = math.log(total_docs / doc_count) + 1
    
    return idf_dict

def calculate_tfidf(tf_dict, idf_dict):
    """d. Calculate TF-IDF scores"""
    tfidf_dict = {}
    for word, tf in tf_dict.items():
        tfidf = tf * idf_dict.get(word, 0)
        tfidf_dict[word] = round(tfidf, 2)
    
    return tfidf_dict

def get_top_n_words(tfidf_dict, n=5):
    """e. Get top N words by TF-IDF score, handling ties alphabetically"""
    # Sort by TF-IDF score (descending), then alphabetically (ascending)
    sorted_words = sorted(tfidf_dict.items(), key=lambda x: (-x[1], x[0]))
    return sorted_words[:n]

def main():
    # Read document names
    textfiles = read_textfiles()
    print(f"Processing {len(textfiles)} documents...")
    
    # Read stopwords
    stopwords = read_stopwords()
    
    # Preprocess all documents
    all_preprocessed = {}
    for textfiles in textfiles:
        print(f"Preprocessing {textfiles}...")
        words = newfile(textfiles, stopwords)
        all_preprocessed[textfiles] = words
        
        # Save preprocessed document
        output_name = f"preproc_{textfiles}"
        with open(output_name, 'w', encoding='utf-8') as f:
            f.write(' '.join(words))
        print(f"  Saved to {output_name}")
    
    # Calculate IDF for all documents
    all_doc_words = list(all_preprocessed.values())
    idf_dict = calculate_idf(all_doc_words)
    
    # Calculate TF-IDF for each document
    for textfiles, words in all_preprocessed.items():
        print(f"\nCalculating TF-IDF for {textfiles}...")
        
        # Calculate TF
        tf_dict = calculate_tf(words)
        
        # Calculate TF-IDF
        tfidf_dict = calculate_tfidf(tf_dict, idf_dict)
        
        # Get top 5 words
        top_words = get_top_n_words(tfidf_dict, n=5)
        
        # Save results
        output_name = f"tfidf_{textfiles}"
        with open(output_name, 'w', encoding='utf-8') as f:
            f.write(f"{top_words}\n")
        print(f"  Top 5 words saved to {output_name}")
        
        # Print to console as well
        print(f"  Top 5 words: {top_words}")

if __name__ == "__main__":
    main()