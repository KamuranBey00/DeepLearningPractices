import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import string
from collections import Counter


positive_sentences = [
    "this is amazing",
    "i love this product",
    "this is fantastic",
    "what a wonderful experience",
    "i am very happy with this",
    "this works perfectly",
    "excellent quality",
    "i highly recommend this",
    "absolutely brilliant",
    "this made my day",
    "superb performance",
    "i really enjoyed this",
    "very satisfying",
    "outstanding result",
    "this is impressive",
    "top notch service",
    "i appreciate this a lot",
    "great value for money",
    "this is delightful",
    "i am pleased with this",
    "wonderful quality",
    "this exceeded expectations",
    "i feel great about this",
    "so useful and effective",
    "really nice experience",
    "this is awesome",
    "very reliable product",
    "i am impressed",
    "great support team",
    "this is beautiful",
    "highly enjoyable",
    "everything is perfect",
    "this is marvelous",
    "such a positive surprise",
    "i like this very much",
    "this is excellent",
    "incredible experience",
    "very comfortable and nice",
    "this feels premium",
    "great design",
    "this is outstanding",
    "best purchase ever",
    "very friendly service",
    "i am satisfied",
    "totally worth it",
    "this is brilliant",
    "smooth and easy to use",
    "very helpful",
    "it performs great",
    "this is lovely",
    "amazing quality",
    "pleasant experience",
    "i truly love this",
    "this is spectacular",
    "very efficient",
    "i had a great time",
    "this is exceptional",
    "extremely useful",
    "great craftsmanship",
    "this is perfect",
    "high quality item",
    "i enjoy using this",
    "very positive experience",
    "this is remarkable",
    "works like a charm",
    "simply the best",
    "this is excellent indeed",
    "totally amazing",
    "very dependable",
    "i feel satisfied",
    "this is inspiring",
    "pleasantly surprised",
    "really great item",
    "this is first class",
    "absolutely wonderful",
    "very elegant design",
    "i admire this",
    "this is refreshing",
    "great overall experience",
    "this is phenomenal",
    "wonderful support",
    "highly trusted quality",
    "this is nice",
    "very enjoyable service",
    "it is excellent",
    "this is extraordinary",
    "love the result",
    "very polished product",
    "this is cheerful",
    "great innovation",
    "fantastic outcome",
    "this is rewarding",
    "really impressive quality",
    "i am delighted",
    "this is superb",
    "absolutely satisfying",
    "best experience so far",
    "this is positive"
]

negative_sentences = [
    "i do not like this",
    "this is terrible",
    "i hate this product",
    "very disappointing",
    "this does not work",
    "awful experience",
    "poor quality",
    "i regret buying this",
    "absolutely horrible",
    "this ruined my day",
    "bad performance",
    "i really disliked this",
    "very frustrating",
    "terrible result",
    "this is unimpressive",
    "worst service ever",
    "i am upset with this",
    "waste of money",
    "this is annoying",
    "i am unhappy with this",
    "horrible quality",
    "this failed expectations",
    "i feel bad about this",
    "so useless and weak",
    "really bad experience",
    "this is awful",
    "very unreliable product",
    "i am disappointed",
    "bad support team",
    "this is ugly",
    "highly unenjoyable",
    "everything is broken",
    "this is dreadful",
    "such a negative surprise",
    "i dislike this very much",
    "this is poor",
    "horrible experience",
    "very uncomfortable and bad",
    "this feels cheap",
    "bad design",
    "this is terrible indeed",
    "worst purchase ever",
    "very rude service",
    "i am dissatisfied",
    "totally not worth it",
    "this is pathetic",
    "hard and annoying to use",
    "very unhelpful",
    "it performs badly",
    "this is nasty",
    "awful quality",
    "unpleasant experience",
    "i truly hate this",
    "this is disastrous",
    "very inefficient",
    "i had a bad time",
    "this is unacceptable",
    "extremely useless",
    "poor craftsmanship",
    "this is flawed",
    "low quality item",
    "i hate using this",
    "very negative experience",
    "this is horrible",
    "fails every time",
    "simply the worst",
    "this is bad indeed",
    "totally awful",
    "very undependable",
    "i feel dissatisfied",
    "this is depressing",
    "unpleasantly surprised",
    "really terrible item",
    "this is second rate",
    "absolutely disgusting",
    "very clumsy design",
    "i resent this",
    "this is tiring",
    "bad overall experience",
    "this is pathetic again",
    "horrible support",
    "low trusted quality",
    "this is mean",
    "very annoying service",
    "it is terrible",
    "this is dreadful again",
    "hate the result",
    "very rough product",
    "this is miserable",
    "bad innovation",
    "terrible outcome",
    "this is discouraging",
    "really disappointing quality",
    "i am frustrated",
    "this is poor again",
    "absolutely unsatisfying",
    "worst experience so far",
    "this is negative"
]

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

data = positive_sentences + negative_sentences
labels = [1] * len(positive_sentences)+ [0] * len(negative_sentences) 

data = [preprocess(sentence) for sentence in data]

all_words =" ".join(data).split() 
words_counts = Counter(all_words)
vocab = {word: idx+1 for idx,(word,_) in enumerate(words_counts.items())}

vocab["<PAD>"] = 0

max_len = 15
def sentence_to_tensor(sentence, vocab, max_len = 15):
    tokens = sentence.split()
    indices = [vocab.get(word,0) for word in tokens]
    indices = indices[:max_len]
    indices +=[0] * (max_len - len(indices))
    return torch.tensor(indices)

X = torch.stack([sentence_to_tensor(sentence, vocab, max_len) for sentence in data])
y = torch.tensor(labels)


X_train, X_test, y_train, y_test = train_test_split(X, y , test_size=0.2, random_state=42)

class TransformerClass(nn.Module):
    
    def __init__(self,vocab_size, embedding_dim, num_heads, num_layers, hidden_dim, num_classes):
        
        super(TransformerClass, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.positional_encoding = nn.Parameter(torch.randn(1, max_len, embedding_dim))
        self.transformer = nn.Transformer(d_model = embedding_dim,
                                         nhead=num_heads,
                                         num_encoder_layers=num_layers,
                                         dim_feedforward=hidden_dim
                                         )
        self.fc = nn.Linear(embedding_dim*max_len, hidden_dim)
        self.out = nn.Linear(hidden_dim, num_classes)
        self.sigmoid = nn.Sigmoid()
        
        
    def forward(self,x):
        embedded = self.embedding(x) + self.positional_encoding
        output = self.transformer(embedded, embedded)
        output = output.view(output.size(0), -1)
        output = torch.relu(self.fc(output))
        output = self.out(output)
        output = self.sigmoid(output)
        return output


        
vocab_size = len(vocab) 
embedding_dim = 32
num_heads = 4
num_layers = 4
hidden_dim = 4
num_classes = 1
        
model = TransformerClass(vocab_size, embedding_dim, num_heads, num_layers, hidden_dim, num_classes)

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr = 0.0005)
        
number_epochs = 200
model.train()
for epoch in range(number_epochs):
    optimizer.zero_grad()
    output = model(X_train.long()).squeeze()
    loss =  criterion(output, y_train.float())
    loss.backward()
    optimizer.step()
    
    print(f"Epoch: {epoch + 1}/ {number_epochs}, Loss: {loss}")


model.eval()

with torch.no_grad():
    y_pred = model(X_test.long()).squeeze()
    y_pred = (y_pred > 0.5).float()
    
    y_pred_training = model(X_train.long()).squeeze()
    y_pred_training = (y_pred_training > 0.5).float()

accuracy = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {accuracy}")

accuracy_train = accuracy_score(y_train, y_pred_training)
print(f"Train Accuracy: {accuracy_train}")
    
        
# this model is overfitted we can solve this by incresing the dataset or lowering the epoch size either one of them is a solid solution

        
        
        
        
        







