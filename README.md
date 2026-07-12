# PII Detection and Redaction Tool

## Overview

A Python-based application that detects and redacts Personally Identifiable Information (PII) from documents using NLP, OCR, Regex, and Machine Learning techniques.

## Features

- Name Detection
- Aadhaar Detection
- PAN Detection
- Passport Detection
- Email Detection
- Phone Number Detection
- Credit Card Detection
- Bank Account Detection
- IFSC Detection
-  Indian Driver license detection
- OCR for scanned documents
- Automatic Redaction

## Technologies

- Python
- PaddleOCR
- Presidio
- spaCy
- GLiNER
- OCR
- Regex
- PyMuPDF
- OpenCV

## Installation
### 1.choose the directory folder
### 2.create a virtual 

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

## Run

python app.py <input file location> <output file location>