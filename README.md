# Detecting Depression Through Tweets

This project builds an NLP pipeline to detect depression in tweets using sentiment analysis and an LSTM deep learning model.

## Steps to Run
1. Download the dataset from Kaggle: https://www.kaggle.com/datasets/arkhoshghalb/depression-dataset
2. Place it as `dataset.csv` inside the project folder.
3. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the notebook (`Detecting_Depression_Tweets.ipynb`) for exploration/training, or the script:
   ```bash
   python main.py
   ```

## Output
- Accuracy ~81%
- F1 Score ~0.80
- Saved model and tokenizer inside `models/` folder.
