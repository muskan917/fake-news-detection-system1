# Fake News Detection System Using Machine Learning with a Web Interface

BCSP-165 BCA project implementation aligned with the submitted project synopsis.

## Technology stack
- Python 3.10+
- Flask and Jinja2
- scikit-learn, Pandas and joblib
- SQLite
- HTML5, CSS3 and JavaScript

## Run locally / on Replit
1. Install dependencies: `pip install -r requirements.txt`
2. Start the application: `python app.py`
3. Open the web preview at the port provided by the environment (default 5000).
4. Sign in using the initial administrator account below and train the model with a suitable dataset.

## Initial administrator account
- Username: `admin`
- Password: `admin123`

Change this password/account before any public deployment. Set a strong persistent `SECRET_KEY` environment variable. Use HTTPS in deployment (`HTTPS=1`) so secure session cookies are enabled.

## Dataset format and training
CSV file must contain `text` and `label` columns. Labels accepted: `FAKE`, `REAL`, `1`, `0`. More than 20% missing/unknown rows are rejected. Duplicate texts and empty cleaned texts are removed. At least 100 valid unique rows and at least 10 examples of each class are required.

The training process uses a stratified 60% training, 20% validation and 20% test split. TF-IDF uses unigrams and bigrams (up to 20,000 features). Logistic Regression, Multinomial Naive Bayes and Random Forest are compared using validation F1-score. The best model is evaluated on the separate test split; accuracy, precision, recall, F1-score and confusion matrix are stored with its model version.

## Features
- User registration, login and logout
- Password hashing, CSRF protection, role-based administrator access
- Temporary login lock after five failed attempts within five minutes
- English news text input from 20 to 5,000 characters
- Text cleaning that retains negation terms such as `not` and `never`
- FAKE/REAL prediction with confidence percentage
- Per-user prediction history and editable feedback
- Administrator CSV upload, model retraining, model-version metrics, confusion matrix, feedback review and usage statistics

## Important limitation
This is an academic screening aid, not a fact-checking authority. Predictions are statistical estimates learned from the training dataset and must not be treated as proof that a claim is true or false. The current implementation accepts English text only; image/video checks, live social-media crawling, source-credibility lookup and other languages are outside the current scope.
