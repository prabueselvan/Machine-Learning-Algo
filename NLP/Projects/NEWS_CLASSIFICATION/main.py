import os
import glob
from src.data.load_data import load_data
from src.data.preprocess import clean_text


# print("Current working directory:", os.getcwd())
# print("Folder exists:", os.path.exists("/data/raw/*"))
# print("Files in folder:", glob.glob("/data/raw/*"))
# df= load_data("NEWS_CLASSIFICATION/data/raw")
# print (df.shape)
# print (df.columns)
# print (df["news_category"].value_counts())


 
# sample = """Global smartphone sales in Q3 fall 5.7% to 36.6 cr units: Gartner"""
 
# print(clean_text(sample))

# # Step 3
from src.data.process_dataset import process_dataset
process_dataset()