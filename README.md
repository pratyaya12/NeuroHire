# NeuroHire

**AI-Powered Resume Screening and Internship Matching System**

NeuroHire is a Python-based project that analyzes candidate resumes and matches them with relevant internship opportunities using Natural Language Processing (NLP).

## Features

- Extracts text from PDF resumes.
- Uses TF-IDF Vectorization to convert text into numerical features.
- Calculates similarity using Cosine Similarity.
- Processes multiple candidate resumes automatically.
- Ranks internship opportunities based on matching scores.
- Generates individual CSV reports for each candidate.

## Tech Stack

- Python
- Pandas
- Scikit-learn
- PyPDF
- TF-IDF
- Cosine Similarity

## Project Structure

```text
NeuroHire/
│
├── data/
│   ├── jobs.csv
│   ├── resume.txt
│   ├── sample_resume.pdf
│   └── sample_resume2.pdf
│
├── src/
│   ├── matcher.py
│   └── pdf_parser.py
│
├── results/
│
├── models/
├── notebooks/
├── tests/
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/pratyaya12/NeuroHire.git
```

Navigate to the project directory:

```bash
cd NeuroHire
```

Install dependencies:

```bash
pip install pandas scikit-learn pypdf
```

## Run the Project

```bash
python -m src.matcher
```

The system processes PDF resumes stored in the `data` folder and generates candidate-wise CSV reports inside the `results` folder.

## How It Works

1. Reads candidate resumes from PDF files.
2. Extracts text using PyPDF.
3. Loads internship descriptions from the dataset.
4. Converts resume and job descriptions into TF-IDF vectors.
5. Calculates cosine similarity scores.
6. Ranks internships according to matching scores.
7. Exports results into CSV files.

## Note

The matching percentage represents textual similarity between a resume and an internship description. It is not a probability of selection or hiring.

## Author

**Pratyaya Amrit Raj**

B.Tech CSE (AI & ML)