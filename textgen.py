# Import dependencies
import numpy as np
import sys
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint

# Load data
with open("frankenstein.txt", "r", encoding="utf-8") as f:
    file = f.read().lower()

# Tokenization
tokenizer = RegexpTokenizer(r'\w+')
tokens = tokenizer.tokenize(file)

# Optionally remove stopwords
tokens = [word for word in tokens if word not in stopwords.words('english')]

print("Total tokens:", len(tokens))
print("Unique tokens:", len(set(tokens)))

# Create word → int mapping
unique_words = sorted(list(set(tokens)))
word_to_int = {w: i for i, w in enumerate(unique_words)}
int_to_word = {i: w for i, w in enumerate(unique_words)}

n_vocab = len(unique_words)
print("Vocabulary size:", n_vocab)

# Prepare input-output pairs
seq_length = 30 
dataX, dataY = [], []

for i in range(0, len(tokens) - seq_length):
    seq_in = tokens[i:i + seq_length]
    seq_out = tokens[i + seq_length]
    dataX.append([word_to_int[word] for word in seq_in])
    dataY.append(word_to_int[seq_out])

n_patterns = len(dataX)
print("Total Patterns:", n_patterns)

# Reshape X and normalize
X = np.reshape(dataX, (n_patterns, seq_length, 1)) / float(n_vocab)

# One hot encode output
y = to_categorical(dataY, num_classes=n_vocab)

# Build the model
model = Sequential([
    LSTM(256, input_shape=(X.shape[1], X.shape[2]), return_sequences=True),
    Dropout(0.2),
    LSTM(256),
    Dropout(0.2),
    Dense(n_vocab, activation="softmax")
])

model.compile(loss="categorical_crossentropy", optimizer="adam")

# Define checkpoint
filepath = "weights-improvement-{epoch:02d}-{loss:.4f}.hdf5"
checkpoint = ModelCheckpoint(filepath, monitor="loss", verbose=1,
                             save_best_only=True, mode="min")
callbacks_list = [checkpoint]

# Train the model
model.fit(X, y, epochs=20, batch_size=128, callbacks=callbacks_list)

# Generate text
# Pick a random seed
start = np.random.randint(0, len(dataX)-1)
pattern = dataX[start]
print("Seed:")
print("\"", ' '.join([int_to_word[value] for value in pattern]), "\"")

# Generate words
for i in range(50):   # generate 50 words
    x = np.reshape(pattern, (1, len(pattern), 1)) / float(n_vocab)
    prediction = model.predict(x, verbose=0)
    index = np.argmax(prediction)
    result = int_to_word[index]
    sys.stdout.write(result + " ")
    pattern.append(index)
    pattern = pattern[1:]
