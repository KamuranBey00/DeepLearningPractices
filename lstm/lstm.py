import torch 
import torch.nn as nn
import torch.optim as optim
from collections import Counter
from itertools import product

text = """Bu ürün beklentimi fazlasıyla karşıladı, kalitesi gerçekten muazzam.,
    Fiyat-performans açısından başarılı bir ürün ama kargo biraz yavaştı.,
    Maalesef hayal kırıklığına uğradım, ürün görseldeki gibi kaliteli değil.,
    Kurulumu çok basit ve kullanımı oldukça pratik, herkese tavsiye ederim.,
    Ürün elime çok hızlı ulaştı ancak paketleme daha özenli olabilirdi."""

words = text.replace(".", "").replace(",","").replace("-","").lower().split()

word_counts = Counter(words)

vocab = sorted(word_counts, key = word_counts.get, reverse=True)

word_to_ix = {word: i for i, word in enumerate(vocab)}

ix_to_word = {i: word for i, word in enumerate(vocab)}

data = [(words[i], words[i+1]) for i in range(len(words) - 1)]

class LSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super(LSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        #input -> embedding -> lstm -> fc -> output
        x = self.embedding(x)
        lstm_out, _ = self.lstm(x.view(1,1,-1))
        output = self.fc(lstm_out.view(1,-1))
        return output

model = LSTM(len(vocab), embedding_dim = 8, hidden_dim= 32)

def prepare_sequence(seq, to_ix):
    return torch.tensor([to_ix[w] for w in seq], dtype = torch.long)

embedding_sizes = [8,16]
hidden_sizes = [32,64]
learning_rates = [0.01,0.005]

best_loss = float("inf")

best_params = {}
print("Hyper parameter tuning begins ...")

for emb_size, hidden_size, lr in product(embedding_sizes,hidden_sizes, learning_rates):
    print(f"Deneme: Embedding: {emb_size}, Hidden: {hidden_size}, learning_rate: {lr}")

    model = LSTM(len(vocab), emb_size, hidden_size)
    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr = lr)
    
    epochs = 50
    total_loss = 0
    for epoch in range(epochs):
        epoch_loss = 0
        for word, next_word in data:
            model.zero_grad()
            input_tensor = prepare_sequence([word], word_to_ix)
            target_tensor = prepare_sequence([next_word], word_to_ix)
            output = model(input_tensor)
            loss = loss_function(output, target_tensor)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {epoch_loss:.5f}")
        total_loss = epoch_loss

    if total_loss < best_loss:
        best_loss = total_loss
        best_params = {"embedding_dim": emb_size, "hidden_dim" : hidden_size, "Learning_rate": lr}
        print()

print(f"Best params: {best_params}")

#%%

final_model = LSTM(len(vocab), best_params['embedding_dim'], best_params['hidden_dim'])
optimizer = optim.Adam(final_model.parameters(), lr = best_params['Learning_rate'])
loss_function = nn.CrossEntropyLoss()
print("Final model training")

epochs = 100 

for epoch in range(epochs):
    epoch_loss = 0
    for word , next_word in data:
        final_model.zero_grad()
        input_tensor = prepare_sequence([word], word_to_ix)
        target_tensor = prepare_sequence([next_word], word_to_ix)
        output = final_model(input_tensor)
        loss = loss_function(output, target_tensor)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {epoch_loss:.5f}")

#%%

def predict_sequence(start_word, num_words):
    current_word = start_word
    output_sequence = [current_word]
    
    for _ in range(num_words):
        with torch.no_grad():
            input_tensor = prepare_sequence([current_word], word_to_ix)
            output = final_model(input_tensor)
            predicted_idx = torch.argmax(output).item()
            predicted_word = ix_to_word[predicted_idx]
            output_sequence.append(predicted_word)
            current_word = predicted_word
    return output_sequence

start_word = "ürün"
num_predictions = 5
predicted_sequence = predict_sequence(start_word, num_predictions)
print(" ".join(predicted_sequence))



