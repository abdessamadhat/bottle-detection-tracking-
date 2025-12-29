#!/usr/bin/env python3
"""
Système de comptage UNIDIRECTIONNEL de bouteilles avec UNE ligne centrale
PRINCIPE : Compte UNIQUEMENT les traversées BAS→HAUT (+1)
Ignore complètement les traversées HAUT→BAS
Compteurs toujours positifs (jamais négatifs)
"""

import cv2
import numpy as np
import time
from collections import defaultdict
import logging

# Configuration du logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class OneWayLineCounter:
    """
    Compteur unidirectionnel pour bouteilles
    Compte UNIQUEMENT les traversées BAS→HAUT avec une ligne centrale
    """
    
    def __init__(self, frame_height, brand_names):
        """
        Initialiser le compteur unidirectionnel
        
        Args:
            frame_height (int): Hauteur de la frame vidéo
            brand_names (list): Liste des noms de marques à tracker
        """
        # Position de la ligne (50% de la hauteur)
        self.line_y = frame_height // 2
        
        # Configuration visuelle de la ligne
        self.line_thickness = 3
        self.line_color = (0, 255, 0)  # Vert néon
        
        # Compteurs par marque (toujours >= 0)
        self.counts = {brand_name: 0 for brand_name in brand_names}
        
        # Historique des trajectoires pour détection de traversée
        self.trajectory_history = defaultdict(list)
        
        # Anti-rebond : dernière traversée par track
        self.last_crossing = {}
        self.cooldown_period = 1.5  # secondes
        
        # PROTECTION TEMPORELLE GLOBALE (6 secondes minimum entre TOUS comptages)
        self.last_any_counting = None  # Timestamp du dernier comptage (n'importe quelle marque)
        self.global_cooldown_period = 6.0  # 6 secondes minimum entre N'IMPORTE QUELS comptages
        
        # PROTECTION TEMPORELLE PAR MARQUE (désactivée au profit du global)
        self.last_brand_counting = {}  # {brand_name: timestamp} - garde pour compatibilité
        self.brand_cooldown_period = 6.0  # 6 secondes minimum entre comptages d'une même marque
        
        # Marge de détection autour de la ligne
        self.crossing_margin = 15  # pixels
        
        # PROTECTION UNICITÉ : Une seule marque par traversée
        self.current_frame_crossings = {}  # {frame_timestamp: {'track_id': X, 'brand': Y}}
        self.frame_crossing_timeout = 0.1  # 100ms pour considérer même "frame logique"
        self.max_crossings_per_frame = 1   # Maximum 1 traversée par "frame logique"
        
        # Statistiques internes
        self.total_crossings = 0
        self.rejected_crossings = 0  # Traversées rejetées (protection unicité)
        self.start_time = time.time()
        
        logger.info(f"✅ OneWayLineCounter initialisé")
        logger.info(f"📍 Ligne à Y={self.line_y}, Marques: {len(brand_names)}")
        logger.info(f"🎯 Mode: BAS→HAUT UNIQUEMENT (+1)")
    
    def update(self, tracks, current_time):
        """
        Mettre à jour le compteur avec les tracks actuels
        Détecte UNIQUEMENT les traversées BAS→HAUT
        
        Args:
            tracks (list): Liste des tracks avec format:
                          [{'track_id': int, 'bbox': (x1,y1,x2,y2), 'brand': str, ...}, ...]
            current_time (float): Timestamp actuel
        """
        if not tracks:
            return
        
        for track in tracks:
            # Extraire informations du track
            track_id = track.get('track_id')
            bbox = track.get('box', track.get('bbox'))
            brand_name = track.get('stable_class', track.get('brand', track.get('class', 'Unknown')))
            
            if track_id is None or bbox is None:
                continue
            
            # Calculer centre Y de la boîte
            x1, y1, x2, y2 = bbox
            center_y = (y1 + y2) / 2
            
            # Ajouter à l'historique de trajectoire
            self.trajectory_history[track_id].append(center_y)
            
            # Limiter historique à 10 dernières positions
            if len(self.trajectory_history[track_id]) > 10:
                self.trajectory_history[track_id] = self.trajectory_history[track_id][-10:]
            
            # Vérifier traversée BAS→HAUT avec validation d'unicité
            crossing_result = self.check_crossing_bottom_to_top(track_id, center_y, brand_name, current_time)
            if crossing_result == 'counted':
                self.total_crossings += 1
            elif crossing_result == 'rejected_duplicate':
                self.rejected_crossings += 1
    
    def check_crossing_bottom_to_top(self, track_id, center_y, brand_name, current_time):
        """
        Détecte UNIQUEMENT les traversées BAS→HAUT avec validation d'unicité stricte
        GARANTIT : 1 seul objet d'1 seule marque compté par traversée
        
        Args:
            track_id (int): ID du track
            center_y (float): Position Y actuelle du centre
            brand_name (str): Nom de la marque
            current_time (float): Timestamp actuel
            
        Returns:
            str: 'counted', 'rejected_duplicate', 'rejected_condition', ou 'rejected_cooldown'
        """
        history = self.trajectory_history[track_id]
        
        if len(history) < 2:
            return 'rejected_condition'  # Pas assez d'historique
        
        # Positions précédente et actuelle
        prev_y = history[-2]
        curr_y = center_y
        
        # CONDITION : BAS→HAUT avec traversée de ligne
        was_below = prev_y > self.line_y
        now_above = curr_y < self.line_y
        crossed_bottom_to_top = was_below and now_above
        
        if not crossed_bottom_to_top:
            return 'rejected_condition'  # Pas une traversée BAS→HAUT
        
        # Vérifier cooldown anti-rebond individuel
        if track_id in self.last_crossing:
            time_since_last = current_time - self.last_crossing[track_id]['time']
            if time_since_last < self.cooldown_period:
                return 'rejected_cooldown'  # Trop récent pour ce track
        
        # 🛑️ PROTECTION TEMPORELLE GLOBALE (6 secondes entre TOUS comptages)
        if self.last_any_counting is not None:
            time_since_any_count = current_time - self.last_any_counting
            if time_since_any_count < self.global_cooldown_period:
                logger.warning(f"🚫 Track #{track_id} ({brand_name}): Traversée rejetée - Dernier comptage il y a {time_since_any_count:.1f}s (minimum {self.global_cooldown_period}s global)")
                self.rejected_crossings += 1
                return 'rejected_global_cooldown'
        
        # 🛑️ VALIDATION UNICITÉ : Vérifier qu'aucune autre traversée récente
        # Nettoyer les anciennes traversées de frame
        self._cleanup_old_frame_crossings(current_time)
        
        # Vérifier que ce track n'a pas déjà été compté récemment
        for crossing_data in self.current_frame_crossings.values():
            if crossing_data['track_id'] == track_id:
                logger.warning(f"🚫 Track #{track_id} ({brand_name}): Déjà compté dans cette frame logique")
                self.rejected_crossings += 1
                return 'rejected_duplicate'
            
            # Vérifier que la même marque n'a pas été comptée récemment dans cette frame
            if crossing_data['brand'] == brand_name:
                logger.warning(f"🚫 Track #{track_id} ({brand_name}): Marque déjà comptée dans cette frame logique")
                self.rejected_crossings += 1
                return 'rejected_duplicate'
        
        # ✅ TRAVERSÉE VALIDÉE - Procéder au comptage
        
        # S'assurer que la marque existe dans les compteurs
        if brand_name not in self.counts:
            self.counts[brand_name] = 0
            logger.warning(f"⚠️  Nouvelle marque détectée: {brand_name}")
        
        # INCRÉMENTER compteur (+1) - UNIQUE GARANTIE
        self.counts[brand_name] += 1
        
        # 🔒 ENREGISTRER TIMESTAMP GLOBAL POUR PROTECTION TEMPORELLE
        self.last_any_counting = current_time
        # Garder aussi par marque pour compatibilité
        self.last_brand_counting[brand_name] = current_time
        
        # Enregistrer dans l'historique de traversées récentes
        self.current_frame_crossings[current_time] = {
            'track_id': track_id,
            'brand': brand_name,
            'position': curr_y,
            'timestamp': current_time
        }
        
        # Enregistrer la traversée pour anti-rebond individuel
        self.last_crossing[track_id] = {
            'time': current_time,
            'brand': brand_name,
            'position': curr_y
        }
        
        # Logger la traversée validée
        logger.info(f"✓ Track #{track_id} | {brand_name} ↑ | Count: {self.counts[brand_name]} | Frame: {len(self.current_frame_crossings)}")
        
        return 'counted'
    
    def _cleanup_old_frame_crossings(self, current_time):
        """
        Nettoyer les traversées de frames trop anciennes
        Maintient seulement les traversées récentes dans la fenêtre temporelle
        """
        cutoff_time = current_time - self.frame_crossing_timeout
        
        # Supprimer les traversées trop anciennes
        old_crossings = []
        for timestamp, crossing_data in self.current_frame_crossings.items():
            if timestamp < cutoff_time:
                old_crossings.append(timestamp)
        
        for old_timestamp in old_crossings:
            del self.current_frame_crossings[old_timestamp]
    
    def draw_line(self, frame):
        """
        Dessiner la ligne de comptage avec indication visuelle de direction
        
        Args:
            frame (np.ndarray): Frame vidéo sur laquelle dessiner
        """
        height, width = frame.shape[:2]
        
        # Ligne principale horizontale (plus fine et discrète)
        cv2.line(frame, (0, self.line_y), (width, self.line_y), 
                self.line_color, 2)  # Épaisseur réduite
        
        # Petite flèche simple (sans texte)
        arrow_x = width - 30
        cv2.arrowedLine(frame, 
                       (arrow_x, self.line_y + 15), 
                       (arrow_x, self.line_y - 15), 
                       self.line_color, 2, tipLength=0.4)
    
    def draw_counts(self, frame):
        """
        Afficher les compteurs par marque (toujours positifs)
        
        Args:
            frame (np.ndarray): Frame vidéo sur laquelle dessiner
        """
        height, width = frame.shape[:2]
        
        # Position du panneau de compteurs (plus compact)
        start_x = 15
        start_y = height - 180  # Plus petit panneau
        panel_width = 280      # Plus étroit
        panel_height = len(self.counts) * 18 + 60  # Plus compact
        
        # Fond semi-transparent pour lisibilité
        overlay = frame.copy()
        cv2.rectangle(overlay, 
                     (start_x - 10, start_y - 40),
                     (start_x + panel_width, start_y + panel_height),
                     (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
        # Bordure du panneau
        cv2.rectangle(frame,
                     (start_x - 10, start_y - 40),
                     (start_x + panel_width, start_y + panel_height),
                     self.line_color, 2)
        
        # Titre du panneau (plus petit)
        cv2.putText(frame, "COMPTEURS BAS->HAUT",
                   (start_x, start_y - 8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                   (0, 255, 255), 1)
        
        # Afficher compteurs pour chaque marque (plus compact)
        y_offset = start_y + 15
        
        # Trier par nom de marque pour affichage cohérent
        sorted_counts = sorted(self.counts.items())
        
        for brand_name, count in sorted_counts:
            # Couleur selon le statut
            if count > 0:
                color = (0, 255, 0)      # Vert pour compteurs actifs
                prefix = "+"
            else:
                color = (120, 120, 120)   # Gris plus discret
                prefix = "-"
            
            # Texte simple et compact
            text = f"{prefix} {brand_name}: {count}"
            
            cv2.putText(frame, text,
                       (start_x, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4,  # Police plus petite
                       color, 1)  # Épaisseur réduite
            
            y_offset += 18  # Espacement réduit
        
        # Séparateur
        cv2.line(frame, (start_x, y_offset), (start_x + 300, y_offset), 
                (100, 100, 100), 1)
        y_offset += 15
        
        # Total (plus compact)
        total = sum(self.counts.values())
        cv2.putText(frame, f"TOTAL: {total}",
                   (start_x, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5,  # Police plus petite
                   (0, 255, 255), 1)  # Épaisseur réduite
        
        # Temps écoulé et taux (plus discret)
        elapsed = time.time() - self.start_time
        rate = total / (elapsed / 60) if elapsed > 0 else 0
        
        y_offset += 18  # Espacement réduit
        cv2.putText(frame, f"Taux: {rate:.1f}/min",
                   (start_x, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35,  # Plus petit
                   (180, 180, 180), 1)
        
        # Statistiques de protection unicité (plus discret)
        if self.rejected_crossings > 0:
            y_offset += 15  # Espacement réduit
            cv2.putText(frame, f"Rejetés: {self.rejected_crossings}",
                       (start_x, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                       (0, 100, 200), 1)
    
    def get_statistics(self):
        """
        Obtenir statistiques détaillées du comptage
        
        Returns:
            dict: Statistiques complètes (valeurs toujours positives)
        """
        elapsed_time = time.time() - self.start_time
        total_count = sum(self.counts.values())
        
        return {
            'counts_by_brand': dict(self.counts),
            'total_count': sum(self.counts.values()),
            'elapsed_time_seconds': elapsed_time,
            'rate_per_minute': (total_count / (elapsed_time / 60)) if elapsed_time > 0 else 0,
            'brands_with_detections': [brand for brand, count in self.counts.items() if count > 0],
            'brands_without_detections': [brand for brand, count in self.counts.items() if count == 0],
            'most_detected_brand': max(self.counts, key=self.counts.get) if self.counts else None,
            'crossing_line_position': self.line_y,
            'total_crossings_detected': self.total_crossings,
            'rejected_crossings': self.rejected_crossings,
            'success_rate': (self.total_crossings / (self.total_crossings + self.rejected_crossings * 100)) if (self.total_crossings + self.rejected_crossings) > 0 else 100.0,
            'unicite_guarantee': True,
            'max_crossings_per_frame': self.max_crossings_per_frame
        }
    
    def reset_counters(self):
        """
        Remettre à zéro tous les compteurs
        """
        self.counts = {brand: 0 for brand in self.counts.keys()}
        self.trajectory_history.clear()
        self.last_crossing.clear()
        self.current_frame_crossings.clear()
        self.last_brand_counting.clear()  # Reset protection temporelle par marque
        self.last_any_counting = None  # Reset protection temporelle globale
        self.total_crossings = 0
        self.rejected_crossings = 0
        self.start_time = time.time()
        
        logger.info("🔄 Compteurs remis à zéro - Protection temporelle globale réinitialisée")
    
    def export_counts(self, filepath=None):
        """
        Exporter les compteurs vers un fichier JSON
        
        Args:
            filepath (str, optional): Chemin du fichier. Si None, génère nom automatique
        """
        import json
        from datetime import datetime
        
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = f"comptage_bouteilles_{timestamp}.json"
        
        stats = self.get_statistics()
        stats['export_timestamp'] = datetime.now().isoformat()
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(stats, f, indent=2, ensure_ascii=False)
            
            logger.info(f"📊 Compteurs exportés vers: {filepath}")
            return filepath
        except Exception as e:
            logger.error(f"❌ Erreur export: {e}")
            return None

# Fonctions utilitaires pour intégration facile

def create_standard_counter(frame_height):
    """
    Créer un compteur avec les marques standard de bouteilles
    
    Args:
        frame_height (int): Hauteur de la frame
        
    Returns:
        OneWayLineCounter: Instance configurée
    """
    standard_brands = [
        'Ain_Atlas', 'Ain_Saiss', 'Aquafina', 'Ciel',
        'Mondariz', 'Oulmes', 'Sidi_Ali', 'Vitalya'
    ]
    
    return OneWayLineCounter(frame_height, standard_brands)

def demo_usage():
    """
    Démonstration d'utilisation du compteur
    """
    print("🚀 Démonstration OneWayLineCounter")
    
    # Créer compteur pour frame 720p
    counter = create_standard_counter(720)
    
    # Simuler quelques tracks
    mock_tracks = [
        {'track_id': 1, 'box': (100, 400, 150, 500), 'stable_class': 'Ciel'},    # En bas
        {'track_id': 2, 'box': (200, 300, 250, 400), 'stable_class': 'Aquafina'}, # Près ligne
    ]
    
    current_time = time.time()
    
    # Premier update (positions initiales)
    counter.update(mock_tracks, current_time)
    
    # Simuler mouvement BAS→HAUT pour track 1
    mock_tracks[0]['box'] = (100, 250, 150, 350)  # Maintenant au-dessus de la ligne
    
    # Deuxième update - devrait détecter traversée
    counter.update(mock_tracks, current_time + 0.1)
    
    # Afficher statistiques
    stats = counter.get_statistics()
    print("📊 Statistiques:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    demo_usage()