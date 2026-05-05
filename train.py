import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from pathlib import Path

from dataset import QuickDrawDistanceDataset
from model import DistanceShapeAE, InvariantAELoss

def train_epoch(model, dataloader, optimizer, criterion, device):
    """Entraînement pour une époque."""
    model.train()
    
    total_loss = 0
    total_recon_loss = 0
    total_inva_loss = 0
    
    pbar = tqdm(dataloader, desc="Training")
    # On récupère maintenant rgb_dist (normal) et rgb_dist_aug (augmenté)
    for rgb_dist, rgb_dist_aug, binary_img, _ in pbar:
        rgb_dist = rgb_dist.to(device)
        rgb_dist_aug = rgb_dist_aug.to(device)
        binary_img = binary_img.to(device)
        
        # Forward pass : Encodeur + Décodeur pour l'image normale
        reconstruction, latent = model(rgb_dist)
        
        # Forward pass : Uniquement Encodeur pour l'image augmentée (pour comparer les latents)
        latent_aug = model.encode(rgb_dist_aug)
        
        # Calcul de la perte (Reconstruction + Invariance)
        loss, recon_loss, inva_loss = criterion(reconstruction, binary_img, latent, latent_aug)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Statistiques
        total_loss += loss.item()
        total_recon_loss += recon_loss.item()
        total_inva_loss += inva_loss.item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'recon': f'{recon_loss.item():.4f}',
            'inva': f'{inva_loss.item():.4f}'
        })
    
    n_batches = len(dataloader)
    return (total_loss / n_batches, 
            total_recon_loss / n_batches, 
            total_inva_loss / n_batches)

def validate(model, dataloader, criterion, device):
    """Validation."""
    model.eval()
    
    total_loss = 0
    total_recon_loss = 0
    
    with torch.no_grad():
        for rgb_dist, rgb_dist_aug, binary_img, _ in dataloader:
            rgb_dist = rgb_dist.to(device)
            rgb_dist_aug = rgb_dist_aug.to(device)
            binary_img = binary_img.to(device)
            
            reconstruction, latent = model(rgb_dist)
            latent_aug = model.encode(rgb_dist_aug)
            
            loss, recon_loss, _ = criterion(reconstruction, binary_img, latent, latent_aug)
            
            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
    
    n_batches = len(dataloader)
    return total_loss / n_batches, total_recon_loss / n_batches

def train_model(data_dir, output_dir, epochs=50, batch_size=64, 
                learning_rate=1e-3, latent_dim=128):
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Datasets
    train_dataset = QuickDrawDistanceDataset(
        data_dir, target_size=64, max_samples_per_class=4000,
        use_augmentation=True # Important pour l'invariance
    )
    
    val_dataset = QuickDrawDistanceDataset(
        data_dir, target_size=64, max_samples_per_class=1000,
        use_augmentation=False # Pas besoin en validation pure
    )
    
    # MODIFICATION MINEURE ICI : Ajout de pin_memory=True pour la GTX 1650
    pin_mem = True if device.type == 'cuda' else False
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=pin_mem)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=pin_mem)
    
    # Modèle
    model = DistanceShapeAE(latent_dim=latent_dim).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    criterion = InvariantAELoss(recon_weight=1.0, invariance_weight=1.0) # Poids équilibrés
    
    best_val_loss = float('inf')
    history = {'train_loss': [], 'val_loss': [], 'recon_loss': []}
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        
        train_loss, train_recon, train_inva = train_epoch(
            model, train_loader, optimizer, criterion, device
        )
        
        val_loss, val_recon = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['recon_loss'].append(val_recon)
        
        print(f"Train Loss: {train_loss:.4f} (Recon: {train_recon:.4f}, Inva: {train_inva:.4f}) | Val Loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'latent_dim': latent_dim
            }, output_dir / 'best_model.pth')
            print(f"Saved best model (val_loss: {val_loss:.4f})")
    
    np.save(output_dir / 'history.npy', history)
    return model, history

if __name__ == "__main__":
    model, history = train_model(
        data_dir="data/quickdraw",  
        output_dir="outputs",
        epochs=50,
        batch_size=128,
        learning_rate=1e-4,
        latent_dim=128
    )