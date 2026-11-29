import pandas as pd
import joblib 

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,accuracy_score, confusion_matrix


df =pd.read_csv("data/processed/cleaned_news.csv")
clean_text = df["clean_text"].fillna("")

model = joblib.load('models/news_model.pkl')
vectorizer = joblib.load('models/tfidf_vectorizer.pkl')

X= vectorizer.transform(df["clean_text"])

y= df["news_category"]


X_train, X_test, y_train, y_test =train_test_split(X, y , test_size=0.2, random_state=42, stratify= y)

predictions = model.predict(X_test)

print ("Classification Report\n : ", classification_report(y_test, predictions))

labels = sorted(y.unique())

print (labels)
 
cm = confusion_matrix(y_test, predictions, labels=labels)
print ("Confusion Matrix: ", cm)

cm_table = pd.DataFrame(cm, index=labels, columns=labels)
 
print("\nConfusion Matrix (rows = actual, columns = predicted)")
print(cm_table)
