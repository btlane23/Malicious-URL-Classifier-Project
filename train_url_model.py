import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Kaggle dataset with "URL" and "Label" columns
DATA_FILE = "phishing_urls.csv" # Kaggle dataset with "URL" and "Label" columns
URL_COLUMN = "URL"
LABEL_COLUMN = "Label"

# Function normalizes URLs so training data and user input look similar (lowecase, remove http://, remove www.)
def normalize_url(raw_url: str) -> str:
    #Converting to string, stripping whitespace, and lowercase
    url = str(raw_url).strip().lower()

    #Removing http:// or https:// or www. from the beginning of the URL
    if url.startswith("http://"):
        url = url[len("http://") :]
    elif url.startswith("https://"):
        url = url[len("https://") :]
    if url.startswith("www."):
        url = url[4:]

    return url

# Function Loads dataset, cleans it, and returns a pandas DataFrame
def load_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Dropping rows with missing values and keeping the URL and Label columns
    df = df[[URL_COLUMN, LABEL_COLUMN]].dropna()

    # Due to larger dataset chosen, decided to sample 100k instead of the 500k dataset for faster training
    if len(df) > 100000:
        print(f"Dataset has {len(df)} rows. Sampling 100000 for training...")
        df = df.sample(n=100000, random_state=42)
    else:
        print(f"Dataset has {len(df)} rows. Using full dataset.")

    # Normalize URLs so they match the format used during prediction time
    df[URL_COLUMN] = df[URL_COLUMN].astype(str).apply(normalize_url)

    return df

# Function splits the dataset into training and testing sets, stratifying by label to maintain class balance
def split_data(df: pd.DataFrame):
    #Extracting URLs and labels
    labels = df[LABEL_COLUMN]
    # Splitting data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        urls,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels, # keeping label ratio balanced in train and test sets
    )
    return X_train, X_test, y_train, y_test

# Function builds a TF-IDF vectorizer that looks at character chunks (3 to 5 characters) within the URL, and ignores very rare chunks (min_df=5)
def build_vectorizer() -> TfidfVectorizer:

    return TfidfVectorizer(
        analyzer="char_wb", # looking at character n-grams within word boundaries (so we get chunks of the URL)
        ngram_range=(3, 5), # looking at char patterns of length 3 to 5 characters
        min_df=5, # ignoring patterns appearing less than 5 times (counted as rare)
    )

# Function trains a ML model on the TF-IDF features
def train_model(X_train_tfidf, y_train) -> LogisticRegression:
    model = LogisticRegression(max_iter=1000) # using logistic regression for binary classification
    model.fit(X_train_tfidf, y_train) # training the model on the training data
    return model

# Function evaluates the model on the test set and prints accuracy and classification metrics
def evaluate_model(model, X_test_tfidf, y_test) -> None:
    # Predicting labels for the test set
    y_pred = model.predict(X_test_tfidf)
    # Calculating accuracy and printing precision, recall, f1-score for each class
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

# Function to save the trained model and vectorizer to disk using joblib
def save_artifacts(model, vectorizer) -> None:
    joblib.dump(model, "url_model.joblib") # saving  ML model to disk
    joblib.dump(vectorizer, "url_vectorizer.joblib") #saving TF-IDF vectorizer to disk
    print("Saved model to url_model.joblib")
    print("Saved vectorizer to url_vectorizer.joblib")

# Main function to run the training pipeline + printouts
def main():
    print("Loading dataset...")
    df = load_dataset(DATA_FILE)
    print("First 5 rows after cleaning:")
    print(df.head())

    print("\nSplitting data into train and test sets...")
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

    print("\nCreating TF-IDF vectorizer...")
    vectorizer = build_vectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train) # Converting training URLs into TF-IDF features
    X_test_tfidf = vectorizer.transform(X_test) # Converting test URLs into TF-IDF features using the same vectorizer

    print("Training model...")
    model = train_model(X_train_tfidf, y_train)

    print("\nEvaluating model...")
    evaluate_model(model, X_test_tfidf, y_test)

    print("\nSaving model and vectorizer...")
    save_artifacts(model, vectorizer)

# Running the main function when this script is executed
if __name__ == "__main__":
    main()