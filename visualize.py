import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from pathlib import Path

from dataset import QuickDrawDistanceDataset
from model import DistanceShapeAE

def visualize_reconstructions(model, dataset, device, n_samples=10, save_path=None):
    """
    Affiche les 3 canaux de distance en entrée et compare la reconstruction à l'original.
    """
    model.eval()
    
    # Création de la figure (4 lignes : Thiel, Squelette, Euclidien, Original|Reconstruction)
    fig, axes = plt.subplots(4, n_samples, figsize=(n_samples * 2.5, 10))
    
    # S'assurer qu'on a assez d'échantillons, sinon on prend le max disponible
    n_samples = min(n_samples, len(dataset))
    indices = np.random.choice(len(dataset), n_samples, replace=False)
    
    with torch.no_grad():
        for idx, sample_idx in enumerate(indices):
            # Récupération des données (rgb_dist contient les 3 canaux)
            rgb_dist, _, binary_img, label = dataset[sample_idx]
            
            # Ajout de la dimension batch et transfert sur GPU (GTX 1650)
            rgb_dist_tensor = rgb_dist.unsqueeze(0).to(device)
            
            # Forward pass (Inférence)
            reconstruction_logits, _ = model(rgb_dist_tensor)
            
            # --- CORRECTION CRUCIALE ---
            # Le modèle n'ayant plus de Sigmoid final (pour la stabilité de la Loss),
            # il faut appliquer le Sigmoid ici pour ramener les valeurs entre 0 et 1.
            reconstruction_prob = torch.sigmoid(reconstruction_logits)
            
            # Conversion en tableaux Numpy pour l'affichage Matplotlib
            rgb_dist_np = rgb_dist.numpy()
            binary_np = binary_img.squeeze(0).numpy()
            recon_np = reconstruction_prob.squeeze().cpu().numpy()
            
            # Nom de la classe si le dataset possède l'attribut CLASSES
            class_name = dataset.CLASSES[label] if hasattr(dataset, 'CLASSES') else f"Classe {label}"
            
            # Ligne 1 : Canal Thiel (Index 0)
            axes[0, idx].imshow(rgb_dist_np[0], cmap='hot', vmin=0, vmax=1)
            axes[0, idx].set_title(f'Thiel\n{class_name}')
            axes[0, idx].axis('off')
            
            # Ligne 2 : Canal Squelette (Index 1)
            axes[1, idx].imshow(rgb_dist_np[1], cmap='hot', vmin=0, vmax=1)
            axes[1, idx].set_title('Skeleton')
            axes[1, idx].axis('off')
            
            # Ligne 3 : Canal Euclidien (Index 2)
            axes[2, idx].imshow(rgb_dist_np[2], cmap='hot', vmin=0, vmax=1)
            axes[2, idx].set_title('Euclidean')
            axes[2, idx].axis('off')
            
            # Ligne 4 : Original (gauche) vs Reconstruction (droite) collés
            combined_img = np.hstack([binary_np, recon_np])
            axes[3, idx].imshow(combined_img, cmap='gray', vmin=0, vmax=1)
            axes[3, idx].set_title('Original | Recon')
            axes[3, idx].axis('off')
            
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Reconstructions sauvegardées dans : {save_path}")
        
    plt.show()

def visualize_latent_space(model, dataset, device, save_path=None):
    """
    Visualise l'espace latent avec t-SNE.
    """
    model.eval()
    
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False)
    
    latents = []
    labels = []
    
    print("Extracting latent codes...")
    with torch.no_grad():
        # CORRECTION : On ignore rgb_dist_aug et binary_img
        for rgb_dist, _, _, label in dataloader:
            rgb_dist = rgb_dist.to(device)
            latent = model.encode(rgb_dist)
            
            latents.append(latent.cpu().numpy())
            labels.append(label.numpy())
    
    latents = np.concatenate(latents, axis=0)
    labels = np.concatenate(labels, axis=0)
    
    print("Computing t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    latents_2d = tsne.fit_transform(latents)
    
    # Visualisation
    plt.figure(figsize=(12, 10))
    
    for class_idx, class_name in enumerate(dataset.CLASSES):
        mask = labels == class_idx
        plt.scatter(latents_2d[mask, 0], latents_2d[mask, 1], 
                   label=class_name, alpha=0.6, s=20)
    
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title('t-SNE Projection of Latent Space')
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def plot_training_history(history_path, save_path=None):
    """
    Affiche l'historique d'entraînement.
    """
    history = np.load(history_path, allow_pickle=True).item()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss totale
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Total Loss')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Loss de reconstruction
    axes[1].plot(history['recon_loss'], label='Reconstruction Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Reconstruction Loss')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def main():
    """Fonction principale de visualisation."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Charger le modèle
    checkpoint = torch.load('outputs/best_model.pth', map_location=device)
    latent_dim = checkpoint['latent_dim']
    
    model = DistanceShapeAE(latent_dim=latent_dim).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Charger le dataset
    dataset = QuickDrawDistanceDataset(
        "data/quickdraw",  # À modifier avec votre vrai chemin
        target_size=64,
        max_samples_per_class=1000,
        use_augmentation=False # CORRECTION : On désactive l'augmentation pour la visualisation
    )
    
    # Visualisations
    output_dir = Path('outputs/visualizations')
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("Visualizing reconstructions...")
    visualize_reconstructions(
        model, dataset, device, n_samples=10,
        save_path=output_dir / 'reconstructions.png'
    )
    
    print("Visualizing latent space...")
    visualize_latent_space(
        model, dataset, device,
        save_path=output_dir / 'latent_space.png'
    )
    
    print("Plotting training history...")
    plot_training_history(
        'outputs/history.npy',
        save_path=output_dir / 'training_history.png'
    )

if __name__ == "__main__":
    main()
    
