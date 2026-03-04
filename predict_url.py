import joblib

# File paths for the saved model and vectorizer
MODEL_PATH = "url_model.joblib"
VECTORIZER_PATH = "url_vectorizer.joblib"

# Classification thresholds, how confident the model needs to be to label a URL as bad or good
SUSPICIOUS_THRESHOLD = 0.85   # 85%+ confidence =  it's bad
SAFE_THRESHOLD = 0.25         # 25% or less = confidence it's bad

# Function to normalize URLs by removing protocol and www, and converting to lowercase
def normalize_url(raw_url: str) -> str:
    url = str(raw_url).strip().lower() # to string, strip whitespace, and lowercase
    # if the URL starts with http://,https://,or www. remove it
    if url.startswith("http://"):
        url = url[len("http://") :]
    elif url.startswith("https://"):
        url = url[len("https://") :]
    if url.startswith("www."):
        url = url[4:]

    return url

# Function to load the trained model and vectorizer from disk using joblib
def load_model_and_vectorizer():
    model = joblib.load(MODEL_PATH) # loading saved classifier
    vectorizer = joblib.load(VECTORIZER_PATH) # load saved vectorizer to convert URLs to features
    return model, vectorizer

# Function calcs model's probability that a URL is bad/malicious based on the features extracted from the URL
def get_bad_probability(model, features) -> float:
    proba = model.predict_proba(features)[0]  # array of probabilities
    classes = list(model.classes_)            # model.classes_ shows class label order (ex: ['bad', 'good'] or ['good', 'bad'])

    # Find which index corresponds to "bad"
    bad_index = classes.index("bad")
    return float(proba[bad_index])

# Function takes a user input URL, normalizes it, extracts features using the vectorizer, gets the probability it's bad from the model, and returns a classification label based on thresholds
def classify_url(model, vectorizer, url: str) -> str:
    cleaned = normalize_url(url) # normalize URL txt (lowercase, no http, no www)
    features = vectorizer.transform([cleaned]) # URL -> TF-IDF features (numbers)

    prob_bad = get_bad_probability(model, features)

    # Decide label based on thresholds
    if prob_bad >= SUSPICIOUS_THRESHOLD:
        status = "Suspicious / Malicious (bad)"
    elif prob_bad <= SAFE_THRESHOLD:
        status = "Likely Legitimate (good)"
    else:
        status = "Not Sure / Needs Further Checking"

    # Including probability output to see confident level
    return f"{status}  [P(bad) = {prob_bad:.3f}]"

# Main function to run the CLI for URL classification
def main():
    # header
    print("Malicious URL Classifier")
    print("Type a URL to check if it is malicious or not. Type 'q' to quit.\n")

    #loading trained model + vectorizer from disk
    model, vectorizer = load_model_and_vectorizer()

    # Loop to continuously ask user for URLs until they quit ('q')
    while True:
        user_input = input("Enter a URL: ").strip()
        if user_input.lower() == "q":
            print("Goodbye! Shutting down...")
            break
        # No empty inputs
        if not user_input:
            print("Please enter a non-empty URL!")
            continue
        # Classify the URL and print the result
        result = classify_url(model, vectorizer, user_input)
        print("Result:", result, "\n")

# Running the main function when this script is executed
if __name__ == "__main__":
    main()