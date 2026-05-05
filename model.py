import torch
import torch.nn as nn

class DistanceShapeAE(nn.Module):
    """
    Auto-encodeur pour formes 2D avec cartes de distance RGB.
    Architecture inspirée de ShapeEmbed[cite: 40, 41].
    """
    
    def __init__(self, latent_dim=128):
        super(DistanceShapeAE, self).__init__()
        
        self.latent_dim = latent_dim
        
        # Encodeur : 4 blocs Conv2d + BatchNorm + ReLU [cite: 40]
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),  # (32, 32, 32)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # (64, 16, 16)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # (128, 8, 8)
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),  # (256, 4, 4)
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        
        # Projection vers espace latent (Code Latent Z) 
        self.fc_encode = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, latent_dim)
        )
        
        # Projection depuis espace latent
        self.fc_decode = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256 * 4 * 4),
            nn.ReLU(inplace=True)
        )
        
        # Décodeur : Réseau de déconvolution [cite: 40]
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # (128, 8, 8)
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # (64, 16, 16)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # (32, 32, 32)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),  # (1, 64, 64)
            # NOTE: Sigmoid retiré ici car intégré dans BCEWithLogitsLoss pour la stabilité
        )
    
    def encode(self, x):
        """Encode l'image RGB en vecteur latent."""
        x = self.encoder(x)
        z = self.fc_encode(x)
        return z
    
    def decode(self, z):
        """Décode le vecteur latent en silhouette binaire."""
        x = self.fc_decode(z)
        x = x.view(-1, 256, 4, 4)
        x = self.decoder(x)
        return x
    
    def forward(self, x):
        """Forward pass complet."""
        z = self.encode(x)
        reconstruction = self.decode(z)
        return reconstruction, z

class InvariantAELoss(nn.Module):
    """
    Fonction de perte combinée (Reconstruction + Invariance).
    """
    
    def __init__(self, recon_weight=1.0, invariance_weight=1.0):
        super(InvariantAELoss, self).__init__()
        self.recon_weight = recon_weight
        self.invariance_weight = invariance_weight
        # Utilisation de WithLogits pour éviter les erreurs "all elements between 0 and 1"
        self.bce = nn.BCEWithLogitsLoss()
        self.mse = nn.MSELoss()
    
    def forward(self, reconstruction, target, latent, latent_aug):
        """
        Calcul de la perte totale mélangeant géométrie et invariance.
        """
        # 1. Perte de reconstruction (Custom recon loss) 
        recon_loss = self.bce(reconstruction, target)
        
        # 2. Perte d'invariance (Regularization loss via MSE sur codes Z) 
        inva_loss = self.mse(latent, latent_aug)
        
        # Somme pondérée des deux composantes
        total_loss = (self.recon_weight * recon_loss) + (self.invariance_weight * inva_loss)
        
        return total_loss, recon_loss, inva_loss