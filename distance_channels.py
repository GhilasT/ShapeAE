import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

def chamfer_thiel_3_4(binary_image):
    """
    Calcule la distance de Chamfrein avec masque de Thiel (3-4).
    Approximation circulaire optimale avec propagation sur toute l'image.
    """
    # Initialisation : l'objet est à 0, le fond est à l'infini
    dist = np.full_like(binary_image, np.inf, dtype=np.float32)
    dist[binary_image > 0] = 0
    
    h, w = binary_image.shape
    
    # Forward pass : on parcourt l'image de haut en bas, gauche à droite
    # (On ne restreint plus au masque binaire pour que la distance se propage dans le fond)
    for i in range(1, h-1):
        for j in range(1, w-1):
            dist[i, j] = min(
                dist[i, j],
                dist[i-1, j] + 3,
                dist[i-1, j-1] + 4,
                dist[i-1, j+1] + 4,
                dist[i, j-1] + 3
            )
    
    # Backward pass : on parcourt de bas en haut, droite à gauche
    for i in range(h-2, 0, -1):
        for j in range(w-2, 0, -1):
            dist[i, j] = min(
                dist[i, j],
                dist[i+1, j] + 3,
                dist[i+1, j-1] + 4,
                dist[i+1, j+1] + 4,
                dist[i, j+1] + 3
            )
    
    # Sécurité anti-NaN (si l'image est totalement vide)
    valid_mask = dist != np.inf
    if not valid_mask.any():
        return np.zeros_like(dist, dtype=np.float32)
    
    # Remplacer les infinis résiduels (les bords extrêmes) par la distance max trouvée
    dist[~valid_mask] = dist[valid_mask].max()
    
    # Inversion et normalisation pour avoir l'objet à 1.0 et le fond lointain à 0.0
    max_val = dist.max()
    if max_val > 0:
        dist = max_val - dist  # L'objet (0) devient max_val, le fond lointain devient 0
        dist = dist / max_val  # Normalisation entre [0, 1]
        
    return dist.astype(np.float32)

def skeleton_channel(binary_image):
    """
    Extrait le squelette morphologique pour capturer la topologie.
    """
    # Squelettisation de la forme binaire
    skeleton = skeletonize(binary_image > 0)
    
    # Calcul de la distance euclidienne depuis le squelette vers le fond
    dist = distance_transform_edt(1 - skeleton.astype(np.uint8))
    
    # Inversion et normalisation : le squelette est à 1.0, le fond s'estompe vers 0.0
    max_dist = dist.max()
    if max_dist > 0:
        dist = max_dist - dist
        dist = dist / max_dist
        
    return dist.astype(np.float32)

def normalized_euclidean_channel(binary_image):
    """
    Carte de distance euclidienne normalisée.
    """
    # Calcul de la distance depuis la silhouette (0) vers l'extérieur (1)
    dist = distance_transform_edt(1 - binary_image.astype(np.uint8))
    
    # Inversion et normalisation : la silhouette est à 1.0, le fond s'estompe vers 0.0
    max_dist = dist.max()
    if max_dist > 0:
        dist = max_dist - dist
        dist = dist / max_dist
        
    return dist.astype(np.float32)

def generate_rgb_distance_channels(binary_image):
    """
    Génère les 3 canaux RGB de distance pour une image binaire.
    
    Returns:
        np.ndarray: Image (3, H, W) avec:
            - Canal 0 (R): Distance Thiel 3-4
            - Canal 1 (G): Squelette
            - Canal 2 (B): Distance euclidienne normalisée
    """
    # S'assurer que l'image est binaire stricte (0 ou 1)
    binary = (binary_image > 0.5).astype(np.uint8)
    
    # Générer les 3 canaux avec la nouvelle logique harmonisée
    r_channel = chamfer_thiel_3_4(binary)
    g_channel = skeleton_channel(binary)
    b_channel = normalized_euclidean_channel(binary)
    
    # Empiler en format Tensor PyTorch/Numpy (C, H, W)
    rgb_distance = np.stack([r_channel, g_channel, b_channel], axis=0)
    
    return rgb_distance.astype(np.float32)