import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from vocabulary import Vocabulary

class Flickr8kDataset(Dataset):
    def __init__(self, img_dir, captions_file, transform=None, freq_threshold=2):
        self.img_dir = img_dir
        self.transform = transform
        
        # chargement données pandas
        df = pd.read_csv(captions_file)
        self.img_names = df['image'].tolist()
        self.captions = df['caption'].tolist()
        
        # construction vocabulaire
        self.vocab = Vocabulary(freq_threshold)
        self.vocab.build_vocabulary(self.captions)

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, index):
        # image
        img_name = self.img_names[index]
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        
        if self.transform is not None:
            image = self.transform(image)
            
        # texte
        caption = self.captions[index]
        
        # transformation phrase en liste de nombres
        numericalized_caption = self.vocab.numericalize(caption)
        
        # conversion en tenseur pytorch
        caption_tensor = torch.tensor(numericalized_caption)
        
        return image, caption_tensor


class CapsCollate:
    """
    Cette classe prend un paquet (batch) d'images et de textes,
    et ajoute des zéros (Padding) aux textes trop courts.
    """
    def __init__(self, pad_idx):
        self.pad_idx = pad_idx

    def __call__(self, batch):
        imgs = [item[0].unsqueeze(0) for item in batch]
        imgs = torch.cat(imgs, dim=0) # On empile les images
        
        targets = [item[1] for item in batch]
        # padding
        targets = pad_sequence(targets, batch_first=True, padding_value=self.pad_idx)
        
        return imgs, targets


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DOSSIER_IMAGES = os.path.join(BASE_DIR, "..", "data", "images")
    FICHIER_TEXTE = os.path.join(BASE_DIR, "..", "data", "captions.txt")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    try:
            mon_dataset = Flickr8kDataset(img_dir=DOSSIER_IMAGES, captions_file=FICHIER_TEXTE, transform=transform)
            print(f"vocabulaire cree; nombre de mots : {len(mon_dataset.vocab)}")
            
            # numero pad
            pad_idx = mon_dataset.vocab.stoi["<PAD>"]
            
            dataloader = DataLoader(
                dataset=mon_dataset, 
                batch_size=4,
                shuffle=True,
                collate_fn=CapsCollate(pad_idx=pad_idx)
            )
            
            images_batch, textes_batch = next(iter(dataloader))
            
            print("\n[------- test du dataLoader (1er batch) -------]")
            print(f"taille du paquet d'images : {images_batch.shape} -> (batch, canaux, hauteur, largeur)")
            print(f"taille du paquet de textes : {textes_batch.shape} -> (batch, longueur de la phrase)")
            print(f"\ntenseur des textes avec le padding (les zéros à la fin) :\n{textes_batch}")
            
    except Exception as e:
        print(f"ERREUR : {e}")