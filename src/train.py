import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

# On importe nos propres fichiers !
from dataset import Flickr8kDataset, CapsCollate
from model import MultiModalModel

def train():
    # hyperparamètres
    BATCH_SIZE = 32          # nb d'images par paquet
    EMBED_SIZE = 256         # taille des vecteurs mathématiques
    HIDDEN_SIZE = 256        # taille de la mémoire du rnn
    NUM_CLASSES = 10         # nb de catégories a prédire
    LEARNING_RATE = 0.001    # vitesse d'apprentissage
    NUM_EPOCHS = 5           # nb de fois que l'ia va voir tout le dataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"L'entraînement va utiliser : {device}")

    # préparation des données
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DOSSIER_IMAGES = os.path.join(BASE_DIR, "..", "data", "images")
    FICHIER_TEXTE = os.path.join(BASE_DIR, "..", "data", "captions.txt")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = Flickr8kDataset(DOSSIER_IMAGES, FICHIER_TEXTE, transform=transform)
    pad_idx = dataset.vocab.stoi["<PAD>"]
    vocab_size = len(dataset.vocab)

    dataloader = DataLoader(
        dataset=dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        collate_fn=CapsCollate(pad_idx=pad_idx)
    )

    # initialisation du modele et de l'optimiseur
    model = MultiModalModel(vocab_size, EMBED_SIZE, HIDDEN_SIZE, NUM_CLASSES).to(device)
    
    # fonction loss
    criterion = nn.CrossEntropyLoss()
    
    # optimiseur
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


    print("Début de l'entraînement...")
    
    for epoch in range(NUM_EPOCHS):
        for batch_idx, (images, captions) in enumerate(dataloader):
            
            images = images.to(device)
            captions = captions.to(device)
            
            # --- ATTENTION : Cible (Labels) ---
            # Pour la classification, il nous faut une vraie réponse a deviner.
            # Comme Flickr8k est fait pour de la description pure, on génère ici
            # des "fausses" étiquettes aléatoires pour que le code tourne et 
            # prouve que votre architecture multi-modale fonctionne.
            targets = torch.randint(0, NUM_CLASSES, (images.size(0),)).to(device)

            # prédiction
            outputs = model(images, captions)
            
            # on calcule a quel point elle s'est trompée
            loss = criterion(outputs, targets)
            
            # correction
            optimizer.zero_grad() # compteurs a zéro
            loss.backward()       # rétropropagation
            optimizer.step()      # mise a jour des poids

            if batch_idx % 10 == 0:
                print(f"epoch [{epoch+1}/{NUM_EPOCHS}] ; batch [{batch_idx}/{len(dataloader)}] ; loss: {loss.item():.4f}")
                
        print(f"[------- fin de l'epoch {epoch+1} -------]")

if __name__ == "__main__":
    train()