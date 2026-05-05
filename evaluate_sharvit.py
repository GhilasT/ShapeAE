import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import cv2
import os
import glob
from scipy.spatial.distance import cosine, euclidean
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
import seaborn as sns
from tqdm import tqdm

from model import DistanceShapeAE
from distance_channels import generate_rgb_distance_channels

class SharvitEvaluator:
    """
    Évaluateur polyvalent pour bases de formes (Sharvit PGM ou QuickDraw NPY).
    """
    
    def __init__(self, model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Charger le checkpoint
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        self.latent_dim = checkpoint.get('latent_dim', 128)
        
        self.model = DistanceShapeAE(latent_dim=self.latent_dim).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Modèle chargé depuis {model_path}")
        print(f"Dimension latente : {self.latent_dim}")
        print(f"Périphérique : {self.device}")

    def load_sharvit_images(self, sharvit_dir, image_size=64):
        """ Charge, binarise et auto-inverse les images Sharvit (PGM). """
        sharvit_path = Path(sharvit_dir)
        extensions = ['*.pgm', '*.PGM', '*.png', '*.jpg', '*.jpeg', '*.bmp']
        
        images, filenames, labels = [], [], []
        file_list = []
        for ext in extensions:
            file_list.extend(list(sharvit_path.rglob(ext)))
            
        if not file_list:
            print(f"Aucun fichier image trouvé dans {sharvit_dir}")
            return [], [], []

        print(f"Chargement de {len(file_list)} images Sharvit...")
        for img_path in tqdm(file_list):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            
            img_resized = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
            
            if img_resized[0, 0] > 127:
                _, img_binary = cv2.threshold(img_resized, 127, 1, cv2.THRESH_BINARY_INV)
            else:
                _, img_binary = cv2.threshold(img_resized, 127, 1, cv2.THRESH_BINARY)
            
            images.append(img_binary)
            filenames.append(img_path.name)
            
            stem = img_path.stem.lower()
            if 'n' in stem and stem.startswith('s'):
                label = stem.split('n')[0]
            else:
                label = ''.join([i for i in stem if not i.isdigit()]).strip('_-')
            labels.append(label)
            
        return images, filenames, labels

    def load_quickdraw_npy(self, data_dir, classes, samples_per_class=100, image_size=64):
        """
        Charge des échantillons à partir de fichiers QuickDraw .npy non vus.
        """
        data_path = Path(data_dir)
        images, filenames, labels = [], [], []

        print(f"Chargement de {len(classes)} classes QuickDraw...")
        for cls in classes:
            file_path = data_path / f"{cls}.npy"
            if not file_path.exists():
                print(f"⚠️ Fichier non trouvé : {file_path}")
                continue
            
            # Chargement des bitmaps (28x28)
            data = np.load(file_path)
            # Sélection aléatoire d'échantillons
            indices = np.random.choice(len(data), min(samples_per_class, len(data)), replace=False)
            
            for i, idx in enumerate(indices):
                img_flat = data[idx]
                img_28 = img_flat.reshape(28, 28)
                
                # Mise au format 64x64 pour le modèle
                img_64 = cv2.resize(img_28, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
                img_binary = (img_64 > 127).astype(np.uint8)
                
                images.append(img_binary)
                filenames.append(f"{cls}_{idx}.npy")
                labels.append(cls)
                
        return images, filenames, labels

    def extract_latent_codes(self, images):
        """ Extrait les codes latents (vecteurs Z). """
        latents = []
        print("Extraction des codes latents...")
        with torch.no_grad():
            for img in tqdm(images):
                rgb_dist = generate_rgb_distance_channels(img)
                tensor = torch.from_numpy(rgb_dist).float().unsqueeze(0).to(self.device)
                latent = self.model.encode(tensor)
                latents.append(latent.cpu().numpy())
        
        return np.vstack(latents)

    def compute_retrieval_metrics(self, similarity_matrix, labels):
        """ Calcule la précision Top-1 (NN) et Top-5. """
        nn_correct = 0
        top5_correct = 0
        n = len(labels)
        
        sim_copy = similarity_matrix.copy()
        np.fill_diagonal(sim_copy, -np.inf)
        
        for i in range(n):
            target = labels[i]
            ranked_idx = np.argsort(sim_copy[i])[::-1]
            
            if labels[ranked_idx[0]] == target:
                nn_correct += 1
            if target in [labels[idx] for idx in ranked_idx[:5]]:
                top5_correct += 1
                
        return (nn_correct / n) * 100, (top5_correct / n) * 100

    def visualize_similarity_matrix(self, similarity_matrix, filenames, title="Similarity Matrix", save_path=None):
        plt.figure(figsize=(12, 10))
        display_step = max(1, len(filenames) // 40)
        sns.heatmap(similarity_matrix, 
                    xticklabels=filenames[::display_step], 
                    yticklabels=filenames[::display_step],
                    cmap='viridis', square=True)
        plt.title(title)
        if save_path: plt.savefig(save_path, dpi=150)
        plt.show()

    def visualize_reconstructions(self, images, filenames, n_samples=8, save_path=None):
        n_samples = min(n_samples, len(images))
        indices = np.random.choice(len(images), n_samples, replace=False)
        fig, axes = plt.subplots(3, n_samples, figsize=(n_samples*3, 9))
        
        with torch.no_grad():
            for idx, img_idx in enumerate(indices):
                img = images[img_idx]
                rgb_dist = generate_rgb_distance_channels(img)
                tensor = torch.from_numpy(rgb_dist).float().unsqueeze(0).to(self.device)
                
                recon_logits, _ = self.model(tensor)
                recon_np = torch.sigmoid(recon_logits).squeeze().cpu().numpy()
                
                axes[0, idx].imshow(img, cmap='gray')
                axes[0, idx].set_title(f"Original\n{filenames[img_idx]}")
                axes[0, idx].axis('off')
                
                axes[1, idx].imshow(rgb_dist.mean(axis=0), cmap='hot')
                axes[1, idx].set_title('Canaux Dist.')
                axes[1, idx].axis('off')
                
                axes[2, idx].imshow(recon_np, cmap='gray', vmin=0, vmax=1)
                axes[2, idx].set_title('Reconstruction')
                axes[2, idx].axis('off')
        
        plt.tight_layout()
        if save_path: plt.savefig(save_path)
        plt.show()

def run_full_evaluation(model_path, data_dir, mode='sharvit', quickdraw_classes=None):
    """
    Lance l'évaluation complète sur Sharvit ou sur de nouveaux sets QuickDraw.
    """
    output_dir = f'outputs/evaluation_{mode}'
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    evaluator = SharvitEvaluator(model_path)
    
    if mode == 'sharvit':
        images, filenames, labels = evaluator.load_sharvit_images(data_dir)
    else:
        images, filenames, labels = evaluator.load_quickdraw_npy(
            data_dir, classes=quickdraw_classes, samples_per_class=50
        )
    
    if not images: return
    
    latents = evaluator.extract_latent_codes(images)
    sim_cosine = cosine_similarity(latents)
    
    top1, top5 = evaluator.compute_retrieval_metrics(sim_cosine, labels)
    
    print(f"\nRÉSULTATS D'ÉVALUATION ({mode.upper()}) :")
    print(f"Précision Top-1 (NN) : {top1:.2f}%")
    print(f"Précision Top-5      : {top5:.2f}%")
    
    evaluator.visualize_similarity_matrix(sim_cosine, filenames, 
                                        title=f"Similarité Cosinus ({mode})",
                                        save_path=output_path/'sim_matrix.png')
    
    evaluator.visualize_reconstructions(images, filenames, 8, output_path/'reconstructions.png')
    np.save(output_path/'latents.npy', latents)

if __name__ == "__main__":
    # --- EVALUATION 1 : SHARVIT ---
    # print("\n--- Evaluation sur Sharvit ---")
    # run_full_evaluation('outputs/best_model.pth', 'data/sharvit', mode='sharvit')

    # --- EVALUATION 2 : NOUVELLES CLASSES QUICKDRAW ---
    print("\n--- Evaluation sur nouvelles classes QuickDraw ---")
    new_classes = ['basket', 'basketball', 'bat', 'bathtub']
    run_full_evaluation(
        model_path='outputs/best_model.pth', 
        data_dir='data/quickdraw', 
        mode='quickdraw_new',
        quickdraw_classes=new_classes
    )