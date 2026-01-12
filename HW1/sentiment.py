import re
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

import gensim.downloader as api

RANDOM_STATE = 42

def safe_nltk_download(pkg: str):
    """
    Download an nltk package if need
    """
    try:
        nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

# 3 a) Dataset Preparation) 
def read_prepare_and_print_counts(path: str = "reviews.tsv"):
    df = pd.read_csv(
        path,
        sep='\t',
        low_memory=False,
        quoting=3,
        on_bad_lines='skip'
    )
    df = df[["review_body", "star_rating"]].copy()
    df.columns = ["review", "rating"]
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["rating"])

    positive_count = int((df["rating"] > 3).sum())
    negative_count = int((df["rating"] <= 2).sum())
    neutral_count = int((df["rating"] == 3).sum())
    print(f"Positive reviews: {positive_count}")
    print(f"Negative reviews: {negative_count}")
    print(f"Neutral reviews: {neutral_count}")

    # drop neutrals and create binary label for sampling
    df = df[df["rating"] != 3]
    df["label"] = (df["rating"] > 3).astype(int)

    return df

def create_balanced_subset(df: pd.DataFrame):
     # iv. Create balanced dataset by sampling 100,000 positive and 100,000 negative reviews
    pos_df = df[df['label'] == 1]
    neg_df = df[df['label'] == 0]

    pos_sample = pos_df.sample(n=100000, random_state=RANDOM_STATE)
    neg_sample = neg_df.sample(n=100000, random_state=RANDOM_STATE)

    # Put the samples together
    balanced_dataset = pd.concat([pos_sample, neg_sample], ignore_index=True)

    # Shuffle the dataset
    # select all rows
    # reset_index(drop=True) reset the index like 1 -> n-1
    balanced_dataset = balanced_dataset.sample(frac=1,random_state=RANDOM_STATE).reset_index(drop=True)

    # v. Split into training (80%) and testing (20%) sets
    x = balanced_dataset['review']
    y = balanced_dataset['label']

    return balanced_dataset

# 3 b) Cleaning 
def basic_clean(text: str):
     # Handle non-string values (like NaN, None)
    if not isinstance(text, str):
        return ''
    
    # convert into lower-case
    text = text.lower()
    
    # remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # remove URL
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    
    # remove non letters (only keep a-z, remove digits and punctuation)
    text = re.sub(r'[^a-z\s]', ' ', text)
    
    # remove extra whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# 3 c) Preprocessing 
def extend_with_nltk(text: str, stop_words, lemmatizer):
    if not text:
        return ""

    # Remove stop words
    words = text.split()

    # Lemmatization (with default settings, no POS tags)
    filtered_words = []
    for word in words:
        if word not in stop_words:
            filtered_words.append(word)

    lemmatized_words = []
    for word in filtered_words:
        lemmatized_words.append(lemmatizer.lemmatize(word))

    words = lemmatized_words
    
    # Join words back into a single string
    text = ' '.join(words)
    
    return text

# 3 c) Preprocessing 
def compute_avg_char_len(series: pd.Series):
    return series.astype(str).str.len().mean()

# 3 d) Feature Extraction) 
def extract_tfidf(train_texts, test_texts): 
    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    rows, cols = X_train.shape
    print(f"TF-IDF matrix shape: ({rows}, {cols})")
    return X_train, X_test

# 3 e) (Model Training & Evaluation)
def evaluate_and_print(model, model_name, X_train, X_test, y_train, y_test):
    # Train the model
    model.fit(X_train, y_train)
    
    # Training predictions
    y_train_pred = model.predict(X_train)
    tr_acc = accuracy_score(y_train, y_train_pred)
    tr_pre = precision_score(y_train, y_train_pred)
    tr_rec = recall_score(y_train, y_train_pred)
    tr_f1  = f1_score(y_train, y_train_pred)
    
    # Testing predictions
    y_test_pred = model.predict(X_test)
    te_acc = accuracy_score(y_test, y_test_pred)
    te_pre = precision_score(y_test, y_test_pred)
    te_rec = recall_score(y_test, y_test_pred)
    te_f1  = f1_score(y_test, y_test_pred)
    
    # Print results
    print(f"{model_name} Training Accuracy: {tr_acc:.4f}")
    print(f"{model_name} Training Precision: {tr_pre:.4f}")
    print(f"{model_name} Training Recall: {tr_rec:.4f}")
    print(f"{model_name} Training F1-score: {tr_f1:.4f}")
    print(f"{model_name} Testing Accuracy: {te_acc:.4f}")
    print(f"{model_name} Testing Precision: {te_pre:.4f}")
    print(f"{model_name} Testing Recall: {te_rec:.4f}")
    print(f"{model_name} Testing F1-score: {te_f1:.4f}")
    
    return model

def preprocess_text_full(text: str, stop_words, lemmatizer):
    cleaned = basic_clean(text)
    return extend_with_nltk(cleaned, stop_words, lemmatizer)


# question Q4 helper functions (minimal, self-contained)
# 4(a) analogies/similarity examples
def print_glove(glove):
    
    # for king - man + woman = queen, princess, prince, crown, throne
    pos = ["king", "woman"]
    neg = ["man"]

    # Keep valid words
    pos_li = []
    for w in pos:
        if w in glove.key_to_index:
            pos_li.append(w)

    neg_li = []
    for w in neg:
        if w in glove.key_to_index:
            neg_li.append(w)

    a = []
    if pos_li or neg_li:
        for w, _ in glove.most_similar(positive=pos_li, negative=neg_li, topn=5):
            a.append(w)

    if a:
        words = ", ".join(a)
    else:
        words = ""

    print(f"king - man + woman = {words}")

    # Outstanding = excellent, fantastic, perfect, exceptional, great
    query = "outstanding"
    b = []
    if query in glove.key_to_index: 
        for v, _ in glove.most_similar(positive=[query], topn=5):
            b.append(v)

    vocab = ", ".join(b) 
    if b:
        vocab = ", ".join(b)
    else:
        vocab = ""
    print(f"Outstanding = {vocab}")

# 4(b) 
def build_glove_features(texts, glove):
    dim = glove.vector_size
    features = np.zeros((len(texts), dim), dtype=np.float32)

    for i, t in enumerate(texts):
        words = str(t).split()
        li = []
        for w in words:
            if w in glove.key_to_index:         
                li.append(glove[w])

        if len(li) > 0:                              
            features[i] = np.mean(li, axis=0).astype(np.float32)
        else:
            features[i] = np.zeros(dim, dtype=np.float32)
    return features

# 4(c) 
def concatenate_glove_features(texts, glove, k=10):
    dim = glove.vector_size
    out = np.zeros((len(texts), k*dim), dtype=np.float32)
    for a, b in enumerate(texts):
        words = str(b).split()[:k]
        row = np.zeros((k, dim), dtype=np.float32)
        for c, d in enumerate(words):
            if d in glove.key_to_index:
                row[c] = glove[d]
        out[a] = row.reshape(-1)
    return out

def statement(model, Xtr, Xte, ytr, yte, prefix):
    model.fit(Xtr, ytr)
    ytr_pred = model.predict(Xtr)
    yte_pred = model.predict(Xte)
    print(f"{prefix} Training Accuracy: {accuracy_score(ytr, ytr_pred):.4f}")
    print(f"{prefix} Training Precision: {precision_score(ytr, ytr_pred):.4f}")
    print(f"{prefix} Training Recall: {recall_score(ytr, ytr_pred):.4f}")
    print(f"{prefix} Training F1-score: {f1_score(ytr, ytr_pred):.4f}")
    print(f"{prefix} Testing Accuracy: {accuracy_score(yte, yte_pred):.4f}")
    print(f"{prefix} Testing Precision: {precision_score(yte, yte_pred):.4f}")
    print(f"{prefix} Testing Recall: {recall_score(yte, yte_pred):.4f}")
    print(f"{prefix} Testing F1-score: {f1_score(yte, yte_pred):.4f}")

def main():

    # 3(a) Dataset Preparation
    # print_original_counts(df)
    # iii
    df = read_prepare_and_print_counts("reviews.tsv")

    # iv. Create balanced dataset
    balanced = create_balanced_subset(df)

    # v. Split into training (80%) and testing (20%) sets
    X = balanced['review'].values
    y = balanced['label'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # 3(b) Data Cleaning
    # Average length before cleaning 
    avg_before = compute_avg_char_len(pd.Series(X_train))

    # # Apply cleaning
    X_train_clean = []
    for t in X_train:
        X_train_clean.append(basic_clean(t))

    avg_after_clean = compute_avg_char_len(pd.Series(X_train_clean))

    # Print statement
    print(f"Average length before cleaning: {avg_before:.4f}")
    print(f"Average length after cleaning: {avg_after_clean:.4f}")

    # 3(c) Preprocessing with NLTK
    # Download NLTK resources
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)

    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    X_train_pre = []
    for t in X_train:
        X_train_pre.append(preprocess_text_full(t, stop_words, lemmatizer))

    X_test_pre = []
    for t in X_test:
        X_test_pre.append(preprocess_text_full(t, stop_words, lemmatizer))

    # 3(c iii.) 
    # Calculate average character length after preprocessing
    avg_after_pre = compute_avg_char_len(pd.Series(X_train_pre))

    # Print the result formatted to 4 decimal places
    print(f"Average length after preprocessing: {avg_after_pre:.4f}")

    # 3(d) TF-IDF Feature Extraction
    Xt_train, Xt_test = extract_tfidf(X_train_pre, X_test_pre)

    # 3(e)
    # (i) Perceptron
    perceptron = Perceptron(random_state=RANDOM_STATE)
    evaluate_and_print(perceptron, "Perceptron", Xt_train, Xt_test, y_train, y_test)

    # (ii) SVM
    svm = LinearSVC(random_state=RANDOM_STATE)
    evaluate_and_print(svm, "SVM", Xt_train, Xt_test, y_train, y_test)

    # (iii) Logistic Regression
    log_reg = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    evaluate_and_print(log_reg, "Logistic Regression", Xt_train, Xt_test, y_train, y_test)


    # QUESTION 4
    # 4(a) 
    glove = api.load("glove-wiki-gigaword-100")
    print_glove(glove)

    # 4(b) Average GloVe 
    Xtr_avg = build_glove_features(X_train_pre, glove)
    Xte_avg = build_glove_features(X_test_pre,  glove)
    scal_avg = StandardScaler(with_mean=True, with_std=True)
    Xtr_avg_s = scal_avg.fit_transform(Xtr_avg)
    Xte_avg_s = scal_avg.transform(Xte_avg)
    mlp_avg = MLPClassifier(hidden_layer_sizes=(50, 10), random_state=RANDOM_STATE, max_iter=20)

    statement(mlp_avg, Xtr_avg_s, Xte_avg_s, y_train, y_test, "Average Feature")

    # 4(c) Concatenate first 10 tokens' GloVe 
    Xtr_con = concatenate_glove_features(X_train_pre, glove, k=10)
    Xte_con = concatenate_glove_features(X_test_pre,  glove, k=10)
    scal_con = StandardScaler(with_mean=True, with_std=True)
    Xtr_c_s = scal_con.fit_transform(Xtr_con)
    Xte_c_s = scal_con.transform(Xte_con)
    mlp_c = MLPClassifier(hidden_layer_sizes=(50, 10), random_state=RANDOM_STATE, max_iter=20)

    statement(mlp_c, Xtr_c_s, Xte_c_s, y_train, y_test, "Concatenated Feature")

main()
