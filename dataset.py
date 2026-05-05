import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
from pathlib import Path
from distance_channels import generate_rgb_distance_channels

class QuickDrawDistanceDataset(Dataset):
    """
    Dataset Quick Draw avec génération de cartes de distance RGB.
    Gère la génération de paires (originale, augmentée) pour l'apprentissage invariant.
    """
    
    CLASSES = [
        'bed', 'baseball_bat', 'banana', 'apple', 'axe', 
        'airplane', 'alarm_clock', 'eiffel_tower', 'bicycle', 
        'book', 'bread'
    ]
    
    def __init__(self, data_dir, target_size=64, max_samples_per_class=5000, 
                 use_augmentation=True):
        self.data_dir = Path(data_dir)
        self.target_size = target_size
        self.use_augmentation = use_augmentation
        
        # Charger toutes les données
        self.images = []
        self.labels = []
        
        for class_idx, class_name in enumerate(self.CLASSES):
            npy_path = self.data_dir / f"{class_name}.npy"
            
            if not npy_path.exists():
                print(f"Warning: {npy_path} not found, skipping...")
                continue
            
            data = np.load(npy_path)
            n_samples = min(len(data), max_samples_per_class)
            data = data[:n_samples]
            
            self.images.append(data)
            self.labels.extend([class_idx] * n_samples)
        
        if self.images:
            self.images = np.concatenate(self.images, axis=0)
            self.labels = np.array(self.labels)
            print(f"Loaded {len(self.images)} images from {len(self.CLASSES)} classes")
        else:
            print("Warning: No data loaded. Check data_dir path.")
    
    def __len__(self):
        return len(self.images)
    
    def augment_binary_image(self, binary_img):
        """Applique une rotation/flip géométrique rigoureuse."""
        # Rotation aléatoire (0, 90, 180, 270)
        k = np.random.randint(0, 4)
        aug_img = np.rot90(binary_img, k).copy()
        
        # Flip horizontal aléatoire
        if np.random.rand() > 0.5:
            aug_img = np.flip(aug_img, axis=1).copy()
            
        return aug_img

    def __getitem__(self, idx):
        # Récupérer l'image 28x28
        img = self.images[idx].reshape(28, 28)
        label = self.labels[idx]
        
        # Binariser
        img = (img > 128).astype(np.uint8)
        
        # Redimensionner à 64x64
        img = cv2.resize(img, (self.target_size, self.target_size), 
                         interpolation=cv2.INTER_NEAREST)
        
        # 1. Générer les 3 canaux pour l'image NORMALE
        rgb_distance = generate_rgb_distance_channels(img)
        
        # 2. Générer les 3 canaux pour l'image AUGMENTÉE (pour l'invariance)
        if self.use_augmentation:
            img_aug = self.augment_binary_image(img)
            rgb_distance_aug = generate_rgb_distance_channels(img_aug)
        else:
            rgb_distance_aug = rgb_distance.copy() # Pas d'augmentation (ex: validation)
        
        # Convertir en tenseurs
        rgb_distance = torch.from_numpy(rgb_distance).float()
        rgb_distance_aug = torch.from_numpy(rgb_distance_aug).float()
        binary_img = torch.from_numpy(img).float().unsqueeze(0)  # (1, H, W)
        
        # On retourne l'entrée, l'entrée augmentée, la cible de reconstruction et le label
        return rgb_distance, rgb_distance_aug, binary_img, label