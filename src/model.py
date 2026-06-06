import torch
import torch.nn as nn
import torchvision.models as models

class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super(EncoderCNN, self).__init__()
        # chargement modele resnet50 
        resnet = models.resnet50(pretrained=True)
        
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
        
        self.fc = nn.Linear(resnet.fc.in_features, embed_size)
        
        self.dropout = nn.Dropout(0.5)

    def forward(self, images):
        features = self.resnet(images)
        
        features = features.view(features.size(0), -1)
        
        features = self.dropout(self.fc(features))
        return features


class DecoderRNN(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers=1):
        super(DecoderRNN, self).__init__()
        # transformation en vecteurs mathématiques
        self.embed = nn.Embedding(vocab_size, embed_size)
        
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)

    def forward(self, captions):
        # mots into vecteurs
        embeddings = self.embed(captions)
        
        lstm_out, (hidden_state, cell_state) = self.lstm(embeddings)
        
        return hidden_state[-1]


class MultiModalModel(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, num_classes):
        super(MultiModalModel, self).__init__()
        
        self.encoder_cnn = EncoderCNN(embed_size)
        self.decoder_rnn = DecoderRNN(vocab_size, embed_size, hidden_size)
        
        fusion_size = embed_size + hidden_size
        
        self.fc1 = nn.Linear(fusion_size, 256)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        
        # classification finale
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, images, captions):
        # image
        img_features = self.encoder_cnn(images)
        
        # texte
        text_features = self.decoder_rnn(captions)
        
        # fusion
        combined_features = torch.cat((img_features, text_features), dim=1)
        
        # décision finale
        x = self.dropout(self.relu(self.fc1(combined_features)))
        output = self.fc2(x)
        
        return output

if __name__ == "__main__":
    dummy_images = torch.randn(4, 3, 224, 224) # 4 images aléatoires
    dummy_captions = torch.randint(0, 5241, (4, 18)) # 4 phrases aléatoires
    
    model = MultiModalModel(vocab_size=5241, embed_size=256, hidden_size=256, num_classes=10)
    
    predictions = model(dummy_images, dummy_captions)
    
    print("modele pret")
    print(f"taille de la prédiction finale : {predictions.shape} -> (Batch, nombre de classes)")