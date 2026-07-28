# Intent-Based Chatbot using PyTorch

A custom AI chatbot built from scratch using **PyTorch** and **Natural Language Processing (NLP)**. The chatbot performs intent classification using a feed-forward neural network trained on a Bag-of-Words representation of user inputs. It supports custom function execution based on detected intents and generates contextual responses from a predefined intents dataset.

## Features

- Intent classification using a custom neural network
- Text preprocessing with tokenization and lemmatization
- Bag-of-Words feature extraction
- Model training using PyTorch
- Custom function mapping for dynamic actions
- Save and load trained models
- Interactive command-line chat interface

## Tech Stack

- Python
- PyTorch
- NumPy
- NLTK
- JSON

## Model Architecture

```
Input Layer (Bag-of-Words)
        │
Fully Connected (128)
        │
ReLU
        │
Dropout (0.5)
        │
Fully Connected (64)
        │
ReLU
        │
Dropout (0.5)
        │
Output Layer (Intent Classes)
```

## Dataset

The chatbot is trained on a custom `intents.json` file containing:

- Intent tags
- Training patterns
- Response templates

Each sentence is:
1. Tokenized
2. Lemmatized
3. Converted into a Bag-of-Words vector
4. Used to train the intent classifier

## Training

The model is trained using:

- Loss Function: CrossEntropyLoss
- Optimizer: Adam
- Learning Rate: 0.001
- Batch Size: 8
- Epochs: 100

The trained weights are saved as:

- `chatbot_model.pth`
- `dimensions.json`

## Project Structure

```
├── chatbot.py
├── intents.json
├── chatbot_model.pth
├── dimensions.json
├── README.md
```

## Example

```
User: hello
Bot: Hi there, how can I help?

User: what is coding?
Bot: Programming, coding or software development, means writing computer code to automate tasks.

User: show my stocks
Bot: ['GS', 'APPL', 'META']
```

## How to Run

1. Install dependencies

```bash
pip install torch nltk numpy
```

2. Download NLTK resources

```python
import nltk
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("stopwords")
```

3. Train the model

```python
assistant.parse_intent()
assistant.prepare_data()
assistant.train_model(batch_size=8, lr=0.001, epochs=100)
assistant.save_model("chatbot_model.pth", "dimensions.json")
```

4. Run the chatbot

```python
assistant.load_model("chatbot_model.pth", "dimensions.json")

while True:
    message = input("Enter the message: ")
    if message == "exit":
        break
    print(assistant.process_message(message))
```

## Future Improvements

- Replace Bag-of-Words with word embeddings
- Use LSTM or Transformer-based architectures
- Add confidence threshold for unknown intents
- Develop a web interface using Flask or FastAPI
- Integrate with LLMs for hybrid conversational AI

## Author

**Swarnajit Roy**
