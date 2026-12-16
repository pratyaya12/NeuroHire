
import os
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.pdf_parser import extract_text


# Step 1: Read job dataset
jobs = pd.read_csv("data/jobs.csv")

# Step 2: Collect job descriptions
job_descriptions = jobs["description"].tolist()

# Step 3: Find all PDF resumes
resume_files = []

for file in os.listdir("data"):
    if file.endswith(".pdf"):
        resume_files.append(file)

# Create results folder if it does not exist
os.makedirs("results", exist_ok=True)

# Step 4: Process each resume
for resume_file in resume_files:

    print("\n==================================")
    print("Candidate:", resume_file)
    print("==================================")

    # Extract resume text
    resume = extract_text("data/" + resume_file)

    # Combine resume and job descriptions
    documents = [resume] + job_descriptions

    # Convert text into numerical vectors
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(documents)

    # Calculate similarity
    similarity_scores = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:]
    )[0]

    # Add matching scores
    results = jobs.copy()
    results["match_score"] = similarity_scores * 100

    # Sort results
    results = results.sort_values(
        by="match_score",
        ascending=False
    )

    # Save candidate results to CSV
    output_file = "results/" + resume_file.replace(".pdf", "_results.csv")

    results.to_csv(output_file, index=False)

    print("Report saved:", output_file)

    # Display results
    for index, job in results.iterrows():

        print("Internship:", job["title"])
        print("Match Score:", round(job["match_score"], 2), "%")
        print("----------------------------------")