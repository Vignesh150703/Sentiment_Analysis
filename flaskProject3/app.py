from flask import Flask, render_template, request, jsonify
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import pandas as pd
import nltk
import matplotlib.pyplot as plt
from io import BytesIO
import base64
nltk.download("vader_lexicon")
app = Flask(__name__)
def generate_bar_chart(sentiment_counts, rating_counts):
    # Create a bar chart for sentiment distribution
    labels = list(sentiment_counts.keys())
    values = list(sentiment_counts.values())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.bar(labels, values, color=['green', 'red', 'grey'])
    ax1.set_title('Sentiment Distribution')
    ax1.set_xlabel('Sentiment')
    ax1.set_ylabel('Count')

    # Create a bar chart for Rating vs No of Review Votes
    rating_labels = sorted(list(rating_counts.keys()))
    rating_values = [rating_counts[label] for label in rating_labels]

    ax2.bar(rating_labels, rating_values, color='blue')
    ax2.set_title('Rating Distribution')
    ax2.set_xlabel('Rating')
    ax2.set_ylabel('No of Review Votes')

    # Save the plot to a BytesIO object
    img = BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)

    # Encode the image as base64 and convert to a data URL
    chart_data = base64.b64encode(img.getvalue()).decode('utf-8')

    plt.close()  # Close the plot to free resources

    return chart_data

@app.route('/', methods=["GET", "POST"])
def main():
    if request.method == "POST":
        try:
            input_type = request.form.get('input_type')

            if input_type == 'text':
                review_text = request.form.get('review')
                if not review_text:
                    return jsonify({'error': 'No review provided'})

                sid = SentimentIntensityAnalyzer()
                score = sid.polarity_scores(review_text)
                compound_score = score["compound"]

                if compound_score >= 0.2:
                    sentiment = "Positive"
                elif compound_score <= -0.2:
                    sentiment = "Negative"
                else:
                    sentiment = "Neutral"

                text_result = {'text': review_text, 'sentiment': sentiment, 'compound_score': compound_score}
                return render_template('page.html', text_result=text_result)

            elif input_type == 'csv':
                if 'file' not in request.files:
                    return jsonify({'error': 'No file part'})

                file = request.files['file']
                if file.filename == '':
                    return jsonify({'error': 'No selected file'})

                if file:
                    df = pd.read_csv(file)
                    sid = SentimentIntensityAnalyzer()
                    results = []
                    rating_counts = df['Rating'].value_counts().to_dict()

                    for index, row in df.iterrows():
                        text = row['Feedback']
                        score = sid.polarity_scores(text)
                        compound_score = score["compound"]

                        if compound_score >= 0.2:
                            sentiment = "Positive"
                        elif compound_score <= -0.2:
                            sentiment = "Negative"
                        else:
                            sentiment = "Neutral"

                        results.append({'text': text, 'sentiment': sentiment, 'compound_score': compound_score})


                    sentiment_counts = pd.DataFrame(results)['sentiment'].value_counts().to_dict()
                    chart_data = generate_bar_chart(sentiment_counts, rating_counts)

                    return render_template('page.html', results=results, chart_data=chart_data)

        except Exception as e:
            return jsonify({'error': str(e)})

    return render_template('page.html')

if __name__ == '__main__':
    app.run(debug=True)