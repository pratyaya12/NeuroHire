
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Step 1: Read candidate resume
with open("data/resume.txt", "r", encoding="utf-8") as file:
    resume = file.read()


# Step 2: Read job dataset
jobs = pd.read_csv("data/jobs.csv")


# Step 3: Collect all job descriptions
job_descriptions = jobs["description"].tolist()


# Step 4: Combine resume and job descriptions
documents = [resume] + job_descriptions


# Step 5: Convert text into numerical vectors
vectorizer = TfidfVectorizer(stop_words="english")

tfidf_matrix = vectorizer.fit_transform(documents)


# Step 6: Calculate similarity
similarity_scores = cosine_similarity(
    tfidf_matrix[0:1],
    tfidf_matrix[1:]
)[0]


# Step 7: Add scores to dataset
jobs["match_score"] = similarity_scores * 100


# Step 8: Sort jobs by matching score
jobs = jobs.sort_values(
    by="match_score",
    ascending=False
)


# Step 9: Display results
print("\n===== NEUROHIRE MATCH RESULTS =====\n")

for index, job in jobs.iterrows():

    print("Internship:", job["title"])

    print("Match Score:", round(job["match_score"], 2), "%")

    print("----------------------------------")
