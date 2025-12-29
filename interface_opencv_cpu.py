# -*- coding: utf-8 -*-
"""
Interface OpenCV pure - CPU uniquement
YOLOv8 détection + ResNet50 classification sur CPU
"""

import cv2
import torch
import torchvision.transforms as transforms
from torchvision import models
import torch.nn as nn
from ultralytics import YOLO
import numpy as np
import time
from PIL import Image
from pathlib import Path
from collections import defaultdict
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter as FilterPyKalman
from filterpy.common import Q_discrete_white_noise
from oneway_line_counter import OneWayLineCounter

class BottleDetectionApp:
    """Interface complète détection + classification CPU"""
    
    def __init__(self):
        # Configuration CPU uniquement
        self.device = torch.device('cpu')
        print(f"🎯 Device utilisé: {self.device}")
        
        # Classes de bouteilles
        self.classes = ['Ain_Atlas', 'Ain_Saiss', 'Aquafina', 'Ciel', 
                       'Mondariz', 'Oulmes', 'Sidi_Ali', 'Vitalya']
        
        # Variables
        self.current_frame = None
        self.is_detecting = False
        self.detection_stats = {
            'total_detections': 0,
            'classification_accuracy': 0,
            'avg_processing_time': 0
        }
        
        # Variables de tracking par marque
        self.tracked_objects = {}
        self.next_track_id = 1
        self.max_distance_threshold = 80
        self.max_frames_missing = 20
        self.class_counts = defaultdict(int)
        self.total_objects_seen = 0
        
        # Tracking spécifique par marque
        self.brand_trackers = {}
        self.next_brand_ids = defaultdict(int)
        
        # Seuils de confiance
        self.min_confidence_threshold = 0.25
        
        # Système de comptage UNIDIRECTIONNEL
        self.oneway_counter = None
        self.counter_initialized = False
        
        # Système de tracking SOTA
        self.tracking_system = self.HybridTrackingSystem()
        self.tracking_system.parent_app = self
        
        # Charger modèles
        self.load_models()
        
        print("✅ Interface initialisée avec tracking SOTA")
    
    def _initialize_oneway_counter(self, frame_height):
        """Initialiser le compteur unidirectionnel"""
        if not self.counter_initialized:
            self.oneway_counter = OneWayLineCounter(
                frame_height=frame_height,
                brand_names=self.classes
            )
            self.counter_initialized = True
            print("🎯 Compteur unidirectionnel initialisé (BAS→HAUT uniquement)")
    
    class SOTATrackedObject:
        """Objet suivi avec tracking SOTA"""
        def __init__(self, track_id, class_name, bbox, confidence):
            self.track_id = track_id
            self.class_name = class_name
            self.bbox = bbox
            self.center = self._get_center(bbox)
            self.confidence = confidence
            self.first_seen = time.time()
            self.last_seen = time.time()
            self.frames_missing = 0
            self.positions = [self.center]
            self.confidences = [confidence]
            self.active = True
            
            # Système de vote
            self.stable_class = class_name
            self.class_votes = defaultdict(lambda: [])
            self.class_votes[class_name].append({'conf': confidence, 'frame': 0, 'weight': 1.0})
            self.detection_count = 1
            
            # Kalman Filter
            self.kalman_filter = self._init_kalman_filter(bbox)
            self.predicted_bbox = bbox
            self.prediction_confidence = 1.0
            
            # Historique
            self.velocity_history = []
            self.size_history = [self._get_bbox_size(bbox)]
            self.trajectory_smoothed = [self.center]
            
            # État de tracking
            self.state = 'confirmed'
            self.confirmation_frames = 3
            self.max_lost_frames = 30
            
            # Features d'apparence
            self.appearance_features = self._extract_appearance_features(bbox)
            self.feature_history = [self.appearance_features]
            
        def _get_center(self, bbox):
            x1, y1, x2, y2 = bbox
            return ((x1 + x2) // 2, (y1 + y2) // 2)
        
        def _get_bbox_size(self, bbox):
            x1, y1, x2, y2 = bbox
            return (x2 - x1, y2 - y1)
        
        def _init_kalman_filter(self, bbox):
            """Initialiser Kalman Filter"""
            kf = FilterPyKalman(dim_x=8, dim_z=4)
            
            x, y = self.center
            w, h = self._get_bbox_size(bbox)
            
            kf.x = np.array([x, y, w, h, 0, 0, 0, 0], dtype=np.float32)
            
            kf.F = np.array([
                [1, 0, 0, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0, 0, 1, 0],
                [0, 0, 0, 1, 0, 0, 0, 1],
                [0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 1]
            ], dtype=np.float32)
            
            kf.H = np.array([
                [1, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 0]
            ], dtype=np.float32)
            
            kf.R *= 10.0
            kf.P *= 1000.0
            kf.Q = Q_discrete_white_noise(dim=2, dt=1, var=0.01, block_size=4)
            
            return kf
        
        def _extract_appearance_features(self, bbox):
            """Extraire features d'apparence"""
            x1, y1, x2, y2 = bbox
            features = np.array([
                x2 - x1,
                y2 - y1,
                (x2 - x1) / (y2 - y1) if y2 != y1 else 1.0,
                self.confidence
            ])
            return features / np.linalg.norm(features)
        
        def update(self, bbox, confidence, detected_class=None):
            """Mise à jour avec Kalman Filter"""
            old_center = self.center
            
            self.kalman_filter.predict()
            
            measurement = np.array([*self._get_center(bbox), *self._get_bbox_size(bbox)])
            self.kalman_filter.update(measurement)
            
            state = self.kalman_filter.x
            predicted_center = (int(state[0]), int(state[1]))
            predicted_size = (max(10, int(state[2])), max(10, int(state[3])))
            
            smoothed_bbox = (
                int(predicted_center[0] - predicted_size[0]//2),
                int(predicted_center[1] - predicted_size[1]//2),
                int(predicted_center[0] + predicted_size[0]//2),
                int(predicted_center[1] + predicted_size[1]//2)
            )
            
            self.bbox = smoothed_bbox
            self.center = predicted_center
            self.confidence = confidence
            self.last_seen = time.time()
            self.frames_missing = 0
            self.detection_count += 1
            
            self.positions.append(self.center)
            self.confidences.append(confidence)
            self.size_history.append(predicted_size)
            
            if detected_class:
                current_frame = self.detection_count
                weight = confidence * (0.95 ** (current_frame - self.detection_count))
                
                self.class_votes[detected_class].append({
                    'conf': confidence,
                    'frame': current_frame,
                    'weight': weight
                })
                
                if self.detection_count >= 3:
                    self.stable_class = self._weighted_vote_classification()
            
            if self.state == 'tentative' and self.detection_count >= self.confirmation_frames:
                self.state = 'confirmed'
            elif self.frames_missing == 0 and self.state == 'lost':
                self.state = 'recovered'
            
            max_history = 60
            if len(self.positions) > max_history:
                self.positions = self.positions[-max_history:]
                self.confidences = self.confidences[-max_history:]
                self.size_history = self.size_history[-max_history:]
            
            new_features = self._extract_appearance_features(bbox)
            self.feature_history.append(new_features)
            if len(self.feature_history) > 10:
                self.feature_history = self.feature_history[-10:]
            
            return {'old_center': old_center, 'new_center': self.center}
        
        def _weighted_vote_classification(self):
            """Vote pondéré"""
            votes = {}
            current_frame = self.detection_count
            
            for class_name, vote_history in self.class_votes.items():
                total_weight = 0
                for vote in vote_history[-20:]:
                    age = current_frame - vote['frame']
                    decay_factor = 0.95 ** age
                    weighted_score = vote['conf'] * vote['weight'] * decay_factor
                    total_weight += weighted_score
                
                votes[class_name] = total_weight
            
            return max(votes, key=votes.get) if votes else self.class_name
        
        def mark_missing(self):
            """Marquer comme manquant"""
            self.frames_missing += 1
            self.kalman_filter.predict()
            
            if self.frames_missing > self.max_lost_frames:
                self.active = False
                self.state = 'lost'
        
        def predict_next_position(self):
            """Prédire position suivante"""
            self.kalman_filter.predict()
            state = self.kalman_filter.x
            
            predicted_center = (int(state[0]), int(state[1]))
            predicted_size = (max(10, int(state[2])), max(10, int(state[3])))
            
            predicted_bbox = (
                int(predicted_center[0] - predicted_size[0]//2),
                int(predicted_center[1] - predicted_size[1]//2),
                int(predicted_center[0] + predicted_size[0]//2),
                int(predicted_center[1] + predicted_size[1]//2)
            )
            
            confidence = max(0.1, self.prediction_confidence * 0.9)
            self.prediction_confidence = confidence
            
            return predicted_bbox, confidence
        
        def get_speed(self):
            """Calculer vitesse"""
            if len(self.positions) < 2:
                return 0
            
            recent_positions = self.positions[-10:]
            if len(recent_positions) < 2:
                return 0
            
            total_distance = 0
            for i in range(1, len(recent_positions)):
                dx = recent_positions[i][0] - recent_positions[i-1][0]
                dy = recent_positions[i][1] - recent_positions[i-1][1]
                distance = np.sqrt(dx**2 + dy**2)
                total_distance += distance
            
            avg_distance_per_frame = total_distance / (len(recent_positions) - 1)
            speed_px_per_sec = avg_distance_per_frame * 30
            
            return speed_px_per_sec
        
        def get_duration(self):
            """Obtenir durée de tracking"""
            return time.time() - self.first_seen
    
    class HybridTrackingSystem:
        """Système de tracking hybride SOTA"""
        def __init__(self):
            self.brand_trackers = {}
            self.next_brand_ids = defaultdict(int)
            self.frame_count = 0
            self.parent_app = None
            
            self.iou_threshold = 0.3
            self.max_distance_threshold = 80
            self.appearance_weight = 0.3
            self.motion_weight = 0.4
            self.iou_weight = 0.3
            
            print("🚀 Système de tracking hybride SOTA initialisé")
        
        def update(self, detections_by_brand):
            """Mise à jour tracking"""
            self.frame_count += 1
            all_results = []
            
            for brand_name, detections in detections_by_brand.items():
                if brand_name not in self.brand_trackers:
                    self.brand_trackers[brand_name] = {}
                
                brand_results = self._update_brand_tracking(brand_name, detections)
                all_results.extend(brand_results)
            
            detected_brands = set(detections_by_brand.keys())
            self._handle_missing_brands(detected_brands)
            self._cleanup_inactive_tracks()
            
            return all_results
        
        def _update_brand_tracking(self, brand_name, detections):
            """Mise à jour tracking pour une marque"""
            brand_tracker = self.brand_trackers[brand_name]
            results = []
            
            if not brand_tracker:
                for detection in detections:
                    track_id = self.next_brand_ids[brand_name]
                    self.next_brand_ids[brand_name] += 1
                    
                    new_track = self.parent_app.SOTATrackedObject(
                        track_id=track_id,
                        class_name=brand_name,
                        bbox=detection['box'],
                        confidence=detection['class_conf']
                    )
                    
                    brand_tracker[track_id] = new_track
                    
                    results.append(self._create_result_from_track(new_track, detection))
                
                return results
            
            track_ids = list(brand_tracker.keys())
            track_centers = np.array([brand_tracker[tid].center for tid in track_ids])
            detection_centers = np.array([d['center'] for d in detections])
            
            if len(detection_centers) == 0:
                for track in brand_tracker.values():
                    track.mark_missing()
                return results
            
            cost_matrix = cdist(track_centers, detection_centers, metric='euclidean')
            
            row_indices, col_indices = linear_sum_assignment(cost_matrix)
            
            matched_tracks = set()
            matched_detections = set()
            
            for row_idx, col_idx in zip(row_indices, col_indices):
                distance = cost_matrix[row_idx, col_idx]
                
                if distance < self.max_distance_threshold:
                    track_id = track_ids[row_idx]
                    detection = detections[col_idx]
                    
                    track = brand_tracker[track_id]
                    track.update(detection['box'], detection['class_conf'], brand_name)
                    
                    matched_tracks.add(track_id)
                    matched_detections.add(col_idx)
                    
                    results.append(self._create_result_from_track(track, detection))
            
            for track_id in track_ids:
                if track_id not in matched_tracks:
                    brand_tracker[track_id].mark_missing()
            
            for det_idx, detection in enumerate(detections):
                if det_idx not in matched_detections:
                    track_id = self.next_brand_ids[brand_name]
                    self.next_brand_ids[brand_name] += 1
                    
                    new_track = self.parent_app.SOTATrackedObject(
                        track_id=track_id,
                        class_name=brand_name,
                        bbox=detection['box'],
                        confidence=detection['class_conf']
                    )
                    
                    brand_tracker[track_id] = new_track
                    results.append(self._create_result_from_track(new_track, detection))
            
            return results
        
        def _create_result_from_track(self, track, detection):
            """Créer résultat depuis track"""
            return {
                'box': track.bbox,
                'detection_conf': detection['detection_conf'],
                'class': track.class_name,
                'class_conf': track.confidence,
                'center': track.center,
                'track_id': track.track_id,
                'brand_track': f"{track.class_name}_{track.track_id}",
                'stable_class': track.stable_class,
                'tracking_state': track.state,
                'speed': track.get_speed(),
                'duration': track.get_duration()
            }
        
        def _handle_missing_brands(self, detected_brands):
            """Gérer marques non détectées"""
            for brand_name in self.brand_trackers.keys():
                if brand_name not in detected_brands:
                    for track in self.brand_trackers[brand_name].values():
                        track.mark_missing()
        
        def _cleanup_inactive_tracks(self):
            """Nettoyer tracks inactifs"""
            for brand_name in list(self.brand_trackers.keys()):
                active_tracks = {k: v for k, v in self.brand_trackers[brand_name].items() if v.active}
                self.brand_trackers[brand_name] = active_tracks
                
                if not active_tracks:
                    del self.brand_trackers[brand_name]
    
    def load_models(self):
        """Charger les modèles sur CPU"""
        print("📦 Chargement des modèles...")
        
        try:
            # YOLOv8 sur CPU
            self.yolo_model = YOLO('yolov8n.pt')
            print("✅ YOLOv8 chargé sur CPU")
            
            # ResNet50 sur CPU
            self.resnet_model = models.resnet50()
            num_features = self.resnet_model.fc.in_features
            
            self.resnet_model.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 1024),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(1024, 512),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(512, len(self.classes))
            )
            
            if Path('best_model_quality.pth').exists():
                self.resnet_model.load_state_dict(torch.load('best_model_quality.pth', map_location='cpu', weights_only=False))
                print("✅ Modèle qualité chargé")
            else:
                print("⚠️ Modèle qualité non trouvé")
            
            self.resnet_model.to(self.device)
            self.resnet_model.eval()
            print("✅ ResNet50 chargé sur CPU")
            
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
        except Exception as e:
            print(f"❌ Erreur chargement modèles: {e}")
    
    def detect_and_classify(self, frame):
        """Détection et classification"""
        start_time = time.time()
        current_detections = []
        
        try:
            yolo_results = self.yolo_model(frame, verbose=False)
            
            for result in yolo_results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        
                        if confidence > 0.4:
                            roi = frame[int(y1):int(y2), int(x1):int(x2)]
                            
                            if roi.size > 0:
                                class_name, class_conf = self.classify_bottle(roi)
                                
                                current_detections.append({
                                    'box': (int(x1), int(y1), int(x2), int(y2)),
                                    'detection_conf': float(confidence),
                                    'class': class_name,
                                    'class_conf': class_conf,
                                    'center': ((int(x1) + int(x2)) // 2, (int(y1) + int(y2)) // 2)
                                })
            
            tracked_results = self.update_tracking(current_detections)
            
            processing_time = time.time() - start_time
            
            return tracked_results
            
        except Exception as e:
            print(f"❌ Erreur détection: {e}")
            return []
    
    def classify_bottle(self, roi):
        """Classification avec ResNet50"""
        try:
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(roi_rgb)
            input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.resnet_model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                confidence, predicted = torch.max(probabilities, 0)
                
                class_name = self.classes[predicted.item()]
                class_conf = confidence.item()
                
                return class_name, class_conf
                
        except Exception as e:
            print(f"❌ Erreur classification: {e}")
            return "Inconnu", 0.0
    
    def update_tracking(self, current_detections):
        """Tracking SOTA"""
        valid_detections = [d for d in current_detections if d['class_conf'] >= self.min_confidence_threshold]
        
        if not valid_detections:
            return self._handle_no_detections()
        
        detections_by_brand = defaultdict(list)
        for detection in valid_detections:
            detections_by_brand[detection['class']].append(detection)
        
        all_results = self.tracking_system.update(detections_by_brand)
        
        self._sync_tracking_stats(all_results)
        
        return all_results
    
    def _handle_no_detections(self):
        """Gérer frame sans détections"""
        predicted_results = []
        
        for brand_tracker in self.tracking_system.brand_trackers.values():
            for track in brand_tracker.values():
                if track.active and track.frames_missing < 10:
                    predicted_bbox, confidence = track.predict_next_position()
                    
                    if confidence > 0.3:
                        predicted_result = {
                            'box': predicted_bbox,
                            'detection_conf': confidence * 0.8,
                            'class': track.stable_class,
                            'class_conf': confidence * 0.8,
                            'center': track.center,
                            'track_id': track.track_id,
                            'brand_track': f"{track.stable_class}_{track.track_id}",
                            'stable_class': track.stable_class,
                            'tracking_state': 'predicted',
                            'is_prediction': True
                        }
                        
                        predicted_results.append(predicted_result)
                        track.mark_missing()
        
        self.tracking_system._cleanup_inactive_tracks()
        
        return predicted_results
    
    def _sync_tracking_stats(self, results):
        """Synchroniser statistiques"""
        self.class_counts.clear()
        self.total_objects_seen = 0
        
        for brand_tracker in self.tracking_system.brand_trackers.values():
            for track in brand_tracker.values():
                self.class_counts[track.stable_class] += 1
                self.total_objects_seen += 1
    
    def draw_detections(self, frame, detections):
        """Dessiner les détections"""
        
        height, width = frame.shape[:2]
        
        if not self.counter_initialized:
            self._initialize_oneway_counter(height)
        
        if self.oneway_counter and detections:
            tracks_for_counter = []
            for detection in detections:
                track_data = {
                    'track_id': detection.get('track_id', 0),
                    'box': detection['box'],
                    'stable_class': detection.get('stable_class', detection.get('class', 'Unknown'))
                }
                tracks_for_counter.append(track_data)
            
            self.oneway_counter.update(tracks_for_counter, time.time())
        
        for detection in detections:
            x1, y1, x2, y2 = detection['box']
            class_name = detection.get('stable_class', detection['class'])
            det_conf = detection['detection_conf']
            class_conf = detection['class_conf']
            track_id = detection.get('track_id', 0)
            brand_track = detection.get('brand_track', f"{class_name}_{track_id}")
            
            colors = {
                'Ain_Atlas': (255, 0, 0), 'Ain_Saiss': (0, 255, 0),
                'Aquafina': (0, 0, 255), 'Ciel': (255, 255, 0),
                'Mondariz': (255, 0, 255), 'Oulmes': (0, 255, 255),
                'Sidi_Ali': (128, 0, 128), 'Vitalya': (255, 128, 0)
            }
            
            color = colors.get(class_name, (255, 255, 255))
            
            tracked_obj = None
            if class_name in self.brand_trackers and track_id in self.brand_trackers[class_name]:
                tracked_obj = self.brand_trackers[class_name][track_id]
            
            thickness = 4 if tracked_obj and tracked_obj.detection_count > 5 else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            stability_indicator = "●" if tracked_obj and tracked_obj.detection_count > 3 else "○"
            label = f"{stability_indicator} {class_name}-{track_id} ({class_conf:.2f})"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 12), 
                         (x1 + label_size[0] + 4, y1), color, -1)
            
            cv2.putText(frame, label, (x1 + 2, y1 - 6), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            if tracked_obj:
                if len(tracked_obj.positions) > 1:
                    points = np.array(tracked_obj.positions[-15:], np.int32)
                    
                    for i in range(1, len(points)):
                        alpha = i / len(points)
                        thickness_traj = max(1, int(3 * alpha))
                        cv2.line(frame, tuple(points[i-1]), tuple(points[i]), color, thickness_traj)
                    
                    center = tracked_obj.center
                    cv2.circle(frame, center, 5, color, -1)
                    cv2.circle(frame, center, 7, (255, 255, 255), 2)
                
                speed = tracked_obj.get_speed()
                duration = tracked_obj.get_duration()
                
                if speed > 3:
                    speed_text = f"V:{speed:.0f}px/s"
                    cv2.putText(frame, speed_text, (x1, y2 + 20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                
                if duration > 1:
                    duration_text = f"T:{duration:.1f}s"
                    cv2.putText(frame, duration_text, (x1, y2 + 35), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        self.draw_oneway_counters(frame)
        
        return frame
    
    def draw_oneway_counters(self, frame):
        """Dessiner le système de comptage unidirectionnel"""
        if not self.counter_initialized:
            height = frame.shape[0]
            self._initialize_oneway_counter(height)
        
        if self.oneway_counter:
            self.oneway_counter.draw_line(frame)
            self.oneway_counter.draw_counts(frame)
    
    def run(self):
        """Lancer l'interface OpenCV"""
        print("🚀 Lancement interface OpenCV CPU...")
        print("📦 Modèles chargés et prêts")
        print("\nCommandes:")
        print("  0 - Webcam")
        print("  1 - Image")
        print("  2 - Vidéo")
        print("  q - Quitter")
        
        while True:
            choice = input("\nChoisissez une option (0/1/2/q): ").strip()
            
            if choice == '0':
                self.start_webcam()
            elif choice == '1':
                self.load_image()
            elif choice == '2':
                self.load_video()
            elif choice.lower() == 'q':
                print("👋 Au revoir!")
                break
            else:
                print("❌ Option invalide")
    
    def start_webcam(self):
        """Démarrer webcam"""
        print("📷 Démarrage webcam... (Appuyez sur 'q' pour quitter)")
        
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        cv2.namedWindow('Détection Bouteilles - CPU', cv2.WINDOW_NORMAL)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            detections = self.detect_and_classify(frame)
            frame_with_detections = self.draw_detections(frame.copy(), detections)
            
            cv2.imshow('Détection Bouteilles - CPU', frame_with_detections)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("📷 Webcam arrêtée")
    
    def load_image(self):
        """Charger une image"""
        print("📁 Entrez le chemin de l'image:")
        file_path = input().strip().strip('"')
        
        if not Path(file_path).exists():
            print("❌ Fichier non trouvé")
            return
        
        frame = cv2.imread(file_path)
        if frame is None:
            print("❌ Impossible de charger l'image")
            return
        
        height, width = frame.shape[:2]
        if width > 640:
            scale = 640 / width
            new_width = 640
            new_height = int(height * scale)
            frame = cv2.resize(frame, (new_width, new_height))
        
        detections = self.detect_and_classify(frame)
        frame_with_detections = self.draw_detections(frame.copy(), detections)
        
        cv2.namedWindow('Détection Bouteilles - CPU', cv2.WINDOW_NORMAL)
        cv2.imshow('Détection Bouteilles - CPU', frame_with_detections)
        
        print(f"📁 Image traitée: {len(detections)} détection(s)")
        print("Appuyez sur une touche pour continuer...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    def load_video(self):
        """Charger une vidéo"""
        print("🎥 Entrez le chemin de la vidéo:")
        file_path = input().strip().strip('"')
        
        if not Path(file_path).exists():
            print("❌ Fichier non trouvé")
            return
        
        cap = cv2.VideoCapture(file_path)
        
        if not cap.isOpened():
            print("❌ Impossible de charger la vidéo")
            return
        
        cv2.namedWindow('Détection Bouteilles - CPU', cv2.WINDOW_NORMAL)
        
        print("🎥 Lecture vidéo... (Appuyez sur 'q' pour quitter)")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            height, width = frame.shape[:2]
            if width > 640:
                scale = 640 / width
                new_width = 640
                new_height = int(height * scale)
                frame = cv2.resize(frame, (new_width, new_height))
            
            detections = self.detect_and_classify(frame)
            frame_with_detections = self.draw_detections(frame.copy(), detections)
            
            cv2.imshow('Détection Bouteilles - CPU', frame_with_detections)
            
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("🎥 Vidéo terminée")

def main():
    """Fonction principale"""
    print("🎯 INTERFACE DÉTECTION BOUTEILLES - CPU")
    print("=" * 50)
    
    try:
        app = BottleDetectionApp()
        app.run()
    except Exception as e:
        print(f"❌ Erreur application: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
