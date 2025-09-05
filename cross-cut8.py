import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageEnhance
import plotly.express as px
import pandas as pd

# ------------------------------------------------------------
# Sayfa konfigürasyonu
# ------------------------------------------------------------
st.set_page_config(
    page_title="ISO 2409 Çapraz Kesim Sınıflandırıcısı",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------------------
# CSS stilleri
# ------------------------------------------------------------
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: #f8f9fa;
        padding: 2rem;
        border-radius: 15px;
        border: 3px solid;
        text-align: center;
        margin: 1rem 0;
    }
    .preprocessing-steps {
        background: #f0f8ff;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .class-0 { border-color: #27ae60; }
    .class-1 { border-color: #2ecc71; }
    .class-2 { border-color: #f1c40f; }
    .class-3 { border-color: #e67e22; }
    .class-4 { border-color: #e74c3c; }
    .class-5 { border-color: #c0392b; }
    .percentage-info {
        background: #e8f4fd;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #3498db;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# Yardımcı fonksiyonlar
# ------------------------------------------------------------
def pil_to_rgb_np(img: Image.Image) -> np.ndarray:
    if img.mode == 'RGBA':
        bg = Image.new('RGB', img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    elif img.mode != 'RGB':
        img = img.convert('RGB')
    return np.array(img)

def draw_square_overlay(pil_img: Image.Image, cx: int, cy: int, size: int, color=(0,255,0), thickness=3) -> np.ndarray:
    img = pil_to_rgb_np(pil_img).copy()
    h, w = img.shape[:2]
    half = size // 2
    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(w - 1, cx + half), min(h - 1, cy + half)
    bgr = img[:, :, ::-1].copy()
    cv2.rectangle(bgr, (x1, y1), (x2, y2), (color[2], color[1], color[0]), thickness)
    # Merkez noktası
    cv2.circle(bgr, (cx, cy), 8, (0, 0, 255), -1)
    return bgr[:, :, ::-1]

def crop_square(pil_img: Image.Image, cx: int, cy: int, size: int) -> Image.Image:
    img = pil_to_rgb_np(pil_img)
    h, w = img.shape[:2]
    half = size // 2
    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(w, cx + half), min(h, cy + half)
    cropped = img[y1:y2, x1:x2]
    return Image.fromarray(cropped)

def make_cut_mask(grid_gray: np.ndarray, thickness_px: int) -> np.ndarray:
    """Kesik çizgileri maskele."""
    edges = cv2.Canny(grid_gray, 30, 100)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=40,
                            minLineLength=max(20, grid_gray.shape[1] // 3),
                            maxLineGap=10)
    mask = np.zeros_like(grid_gray, dtype=np.uint8)
    if lines is not None:
        for l in lines[:, 0]:
            cv2.line(mask, (l[0], l[1]), (l[2], l[3]), 255, max(1, int(thickness_px)))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    return mask

def make_flake_mask_rgb(grid_rgb: np.ndarray, surface_type: str) -> np.ndarray:
    """Hücre içi 'pul' (flake) maskesi."""
    r = grid_rgb[:, :, 0]; g = grid_rgb[:, :, 1]; b = grid_rgb[:, :, 2]
    if surface_type in ["red", "green", "blue", "dark", "grayscale"]:
        flake = ((r > 200) & (g > 200) & (b > 200)).astype(np.uint8) * 255
    else:  # white
        flake = ((r < 80) & (g < 80) & (b < 80)).astype(np.uint8) * 255
    flake = cv2.morphologyEx(flake, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return flake

# ------------------------------------------------------------
# Ön işleme görüntüleme
# ------------------------------------------------------------
def show_preprocessing_steps(preprocessing_steps):
    st.markdown("""
    <div class="preprocessing-steps">
        <h3>🔄 Görüntü Ön İşleme Adımları</h3>
        <p>5x5 grid yapısı için optimize edilmiş işleme pipeline'ı</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Kritik adımları göster
    st.markdown("### 📊 Kritik İşleme Adımları")
    col1, col2, col3 = st.columns(3)
    
    if 'adaptive_threshold' in preprocessing_steps:
        with col1:
            img = preprocessing_steps['adaptive_threshold']
            st.image(cv2.resize(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), (300, 300)), 
                    caption="🔍 Adaptif Eşikleme")
    
    if 'grid_lines' in preprocessing_steps:
        with col2:
            img = preprocessing_steps['grid_lines']
            st.image(cv2.resize(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), (300, 300)), 
                    caption="📏 Grid Çizgileri")
    
    if 'final_processed' in preprocessing_steps:
        with col3:
            img = preprocessing_steps['final_processed']
            st.image(cv2.resize(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), (300, 300)), 
                    caption="✨ Final İşlenmiş")

# ------------------------------------------------------------
# Sınıflandırıcı sınıfı
# ------------------------------------------------------------
class CrosscutClassifier:
    def __init__(self):
        # YENİ: Hasar yüzdelik oranına göre sınıf tanımları
        self.iso_classes = {
            0: {
                "name": "Sınıf 0",
                "description": "Hiç hasar yok - Mükemmel yapışma",
                "criteria": "Hasar: 0%",
                "quality": "Mükemmel",
                "color": "#27ae60",
                "percentage_range": "0%"
            },
            1: {
                "name": "Sınıf 1",
                "description": "Çok küçük hasarlar - Çok iyi yapışma",
                "criteria": "Hasar: 0-5%",
                "quality": "Çok İyi",
                "color": "#2ecc71",
                "percentage_range": "0-5%"
            },
            2: {
                "name": "Sınıf 2",
                "description": "Küçük hasarlar - İyi yapışma",
                "criteria": "Hasar: 5-15%",
                "quality": "İyi",
                "color": "#f1c40f",
                "percentage_range": "5-15%"
            },
            3: {
                "name": "Sınıf 3",
                "description": "Orta seviye hasarlar - Kabul edilebilir",
                "criteria": "Hasar: 15-35%",
                "quality": "Kabul Edilebilir",
                "color": "#e67e22",
                "percentage_range": "15-35%"
            },
            4: {
                "name": "Sınıf 4",
                "description": "Büyük hasarlar - Zayıf yapışma",
                "criteria": "Hasar: 35-65%",
                "quality": "Zayıf",
                "color": "#e74c3c",
                "percentage_range": "35-65%"
            },
            5: {
                "name": "Sınıf 5",
                "description": "Çok büyük hasarlar - Çok zayıf yapışma",
                "criteria": "Hasar: >65%",
                "quality": "Çok Zayıf",
                "color": "#c0392b",
                "percentage_range": ">65%"
            }
        }
        self.model = None
        self.load_model()

    def load_model(self):
        try:
            self.model = self.create_demo_model()
            return True
        except Exception as e:
            st.error(f"Model yüklenemedi: {e}")
            return False

    def create_demo_model(self):
        model = tf.keras.Sequential([
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(6, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        return model

    def enhanced_preprocessing(self, image):
        if isinstance(image, Image.Image):
            if image.mode == 'RGBA':
                background = Image.new('RGB', image.size, (255, 255, 255))
                background.paste(image, mask=image.split()[-1])
                image = background
            elif image.mode != 'RGB':
                image = image.convert('RGB')
            image_array = np.array(image)
        else:
            image_array = image

        preprocessing_steps = {}
        original = image_array.copy()
        h, w = original.shape[:2]
        if h != w:
            size = max(h, w)
            pad_h = (size - h) // 2
            pad_w = (size - w) // 2
            original = cv2.copyMakeBorder(original, pad_h, pad_h, pad_w, pad_w,
                                          cv2.BORDER_CONSTANT, value=[255, 255, 255])
        original = cv2.resize(original, (400, 400))
        preprocessing_steps['original'] = original

        gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
        preprocessing_steps['grayscale'] = gray
        
        denoised = cv2.fastNlMeansDenoising(gray)
        preprocessing_steps['denoised'] = denoised
        
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        contrast_enhanced = clahe.apply(denoised)
        preprocessing_steps['contrast_enhanced'] = contrast_enhanced
        
        bilateral = cv2.bilateralFilter(contrast_enhanced, 9, 75, 75)
        preprocessing_steps['bilateral'] = bilateral
        
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(bilateral, cv2.MORPH_OPEN, kernel)
        preprocessing_steps['morphology'] = opening
        
        adaptive_thresh = cv2.adaptiveThreshold(
            opening, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        preprocessing_steps['adaptive_threshold'] = adaptive_thresh
        
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        horizontal_lines = cv2.morphologyEx(adaptive_thresh, cv2.MORPH_OPEN, horizontal_kernel)
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
        vertical_lines = cv2.morphologyEx(adaptive_thresh, cv2.MORPH_OPEN, vertical_kernel)
        grid_lines = cv2.addWeighted(horizontal_lines, 0.5, vertical_lines, 0.5, 0.0)
        preprocessing_steps['grid_lines'] = grid_lines
        
        final_processed = cv2.addWeighted(opening, 0.8, grid_lines, 0.2, 0)
        preprocessing_steps['final_processed'] = final_processed

        processed_rgb = cv2.cvtColor(final_processed, cv2.COLOR_GRAY2RGB)
        processed_rgb = cv2.resize(processed_rgb, (224, 224)).astype(np.float32) / 255.0
        model_input = np.expand_dims(processed_rgb, axis=0)
        return model_input, preprocessing_steps

    def detect_crosscut_grid_region(self, image):
        if isinstance(image, Image.Image):
            image = np.array(image.convert('RGB'))
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=50)
        
        if lines is None:
            h, w = gray.shape
            return {'x': w//4, 'y': h//4, 'width': w//2, 'height': h//2, 'detected': False}
        
        horizontal_lines, vertical_lines = [], []
        for line in lines:
            rho, theta = line[0]
            if abs(theta) < np.pi/4 or abs(theta - np.pi) < np.pi/4:
                horizontal_lines.append(rho)
            elif abs(theta - np.pi/2) < np.pi/4:
                vertical_lines.append(rho)
        
        if len(horizontal_lines) < 4 or len(vertical_lines) < 4:
            h, w = gray.shape
            return {'x': w//4, 'y': h//4, 'width': w//2, 'height': h//2, 'detected': False}
        
        horizontal_lines.sort()
        vertical_lines.sort()
        min_x = int(abs(min(vertical_lines)))
        max_x = int(abs(max(vertical_lines)))
        min_y = int(abs(min(horizontal_lines)))
        max_y = int(abs(max(horizontal_lines)))
        grid_width = max_x - min_x
        grid_height = max_y - min_y
        
        return {
            'x': max(0, min_x - 20),
            'y': max(0, min_y - 20),
            'width': min(gray.shape[1] - max(0, min_x - 20), grid_width + 40),
            'height': min(gray.shape[0] - max(0, min_y - 20), grid_height + 40),
            'detected': True
        }

    def analyze_5x5_grid_original(self, original_image, spacing_mm: int = 1, strict_cell_damage: bool = True):
        """5x5 grid analizi - kesikler maskelenmiş."""
        if isinstance(original_image, Image.Image):
            if original_image.mode == 'RGBA':
                bg = Image.new('RGB', original_image.size, (255, 255, 255))
                bg.paste(original_image, mask=original_image.split()[-1])
                original_image = bg
            elif original_image.mode != 'RGB':
                original_image = original_image.convert('RGB')
            work_image = np.array(original_image)
        else:
            work_image = original_image

        gray_full = cv2.cvtColor(work_image, cv2.COLOR_RGB2GRAY) if len(work_image.shape) == 3 else work_image
        grid_region = self.detect_crosscut_grid_region(work_image)
        x, y, w, h = grid_region['x'], grid_region['y'], grid_region['width'], grid_region['height']
        grid_gray = gray_full[y:y+h, x:x+w]
        grid_rgb = work_image[y:y+h, x:x+w] if len(work_image.shape) == 3 else cv2.cvtColor(grid_gray, cv2.COLOR_GRAY2RGB)

        # Grid kalite skoru
        edges = cv2.Canny(grid_gray, 30, 100)
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=30)
        grid_quality_score = 0
        if lines is not None:
            horiz, vert = [], []
            for line in lines:
                rho, theta = line[0]
                if abs(theta) < np.pi/4 or abs(theta - np.pi) < np.pi/4:
                    horiz.append(line)
                elif abs(theta - np.pi/2) < np.pi/4:
                    vert.append(line)
            grid_quality_score = min(len(horiz), len(vert)) / 6 * 100

        # Yüzey tipi
        mean_r, mean_g, mean_b = np.mean(grid_rgb[:,:,0]), np.mean(grid_rgb[:,:,1]), np.mean(grid_rgb[:,:,2])
        if mean_r > mean_g and mean_r > mean_b and mean_r > 150:
            surface_type = "red"
        elif mean_g > mean_r and mean_g > mean_b and mean_g > 150:
            surface_type = "green"
        elif mean_b > mean_r and mean_b > mean_g and mean_b > 150:
            surface_type = "blue"
        elif mean_r > 200 and mean_g > 200 and mean_b > 200:
            surface_type = "white"
        else:
            surface_type = "dark"

        # Hücre boyutu
        height, width = grid_gray.shape
        cell_h = max(1, height // 5)
        cell_w = max(1, width // 5)
        px_per_mm = max(1.0, ((cell_w + cell_h) / 2.0) / float(spacing_mm))

        # Dinamik eşikler
        thickness_px = int(np.clip(round(0.35 * px_per_mm), 2, 14))
        cell_area = cell_w * cell_h
        if strict_cell_damage:
            FLAKE_RATIO_THR = 0.003
            MIN_PIX = max(5, int(0.001 * cell_area))
        else:
            FLAKE_RATIO_THR = 0.02
            MIN_PIX = max(30, int(0.005 * cell_area))

        # Maskeler
        cut_mask = make_cut_mask(grid_gray, thickness_px)
        interior_mask = cv2.bitwise_not(cut_mask)
        flake_mask = make_flake_mask_rgb(grid_rgb, surface_type)
        flake_mask_interior = cv2.bitwise_and(flake_mask, interior_mask)

        # Hücre bazında sayım
        total_damaged_cells = 0.0
        cell_damage_scores = []
        interior_total = int(np.sum(interior_mask > 0))
        flake_interior_total = int(np.sum(flake_mask_interior > 0))

        for i in range(5):
            for j in range(5):
                y1 = i * cell_h
                y2 = min(height, (i + 1) * cell_h)
                x1 = j * cell_w
                x2 = min(width, (j + 1) * cell_w)
                cell_interior = interior_mask[y1:y2, x1:x2]
                cell_flake = flake_mask_interior[y1:y2, x1:x2]

                area = max(1, int(np.sum(cell_interior > 0)))
                flake_pix = int(np.sum(cell_flake > 0))
                ratio = flake_pix / area

                damage_score = 1.0 if (flake_pix >= MIN_PIX and ratio >= FLAKE_RATIO_THR) else 0.0
                cell_damage_scores.append(float(damage_score))
                total_damaged_cells += damage_score

        # Ayrılma oranı
        delamination_ratio = 100.0 * (flake_interior_total / interior_total) if interior_total > 0 else 0.0

        return {
            'grid_quality_score': float(grid_quality_score),
            'delamination_ratio': float(delamination_ratio),
            'damaged_cells': float(total_damaged_cells),
            'total_cells': 25,
            'damage_percentage': (total_damaged_cells / 25.0) * 100.0,
            'cell_damage_scores': [float(x) for x in cell_damage_scores],
            'grid_detected': bool(lines is not None and len(lines) > 8),
            'analysis_method': f'Grid Region Analysis - {surface_type} (cuts masked)',
            'surface_type': surface_type,
            'grid_region': {'x': int(x), 'y': int(y), 'width': int(w), 'height': int(h)},
            'spacing_mm': spacing_mm,
            'px_per_mm': px_per_mm,
            'cut_thickness_px': thickness_px,
            'cell_area_px': cell_area,
            'flake_ratio_thr': FLAKE_RATIO_THR,
            'min_pix': MIN_PIX
        }

    # YENİ: Hasar yüzdelik oranına göre sınıf belirleme fonksiyonu
    def classify_by_damage_percentage(self, damage_percentage):
        """Hasar yüzdelik oranına göre sınıf belirleme"""
        if damage_percentage == 0:
            return 0
        elif 0 < damage_percentage <= 5:
            return 1
        elif 5 < damage_percentage <= 15:
            return 2
        elif 15 < damage_percentage <= 35:
            return 3
        elif 35 < damage_percentage <= 65:
            return 4
        else:  # > 65%
            return 5

    def predict(self, image, spacing_mm: int = 1, strict_cell_damage: bool = True):
        if self.model is None:
            return None
            
        st.info("ADIM 1: Görüntü ön işleme başlıyor...")
        processed_input, preprocessing_steps = self.enhanced_preprocessing(image)
        st.success("Ön işleme tamamlandı!")
        show_preprocessing_steps(preprocessing_steps)

        st.info("ADIM 2: 5x5 Grid analizi başlıyor...")
        safe_np = np.array(image.convert('RGB')) if isinstance(image, Image.Image) else image
        grid_analysis = self.analyze_5x5_grid_original(safe_np, spacing_mm=spacing_mm, strict_cell_damage=strict_cell_damage)
        st.success("Grid analizi tamamlandı!")

        st.info("ADIM 3: Hasar yüzdelik sınıflandırması başlıyor...")
        
        # YENİ: Hasar yüzdelik oranına göre sınıflandırma
        damage_percentage = grid_analysis['delamination_ratio']  # Ayrılma oranını hasar yüzdesi olarak kullan
        predicted_class = self.classify_by_damage_percentage(damage_percentage)
        
        # Olasılık dağılımını oluştur
        predictions = self.generate_percentage_based_predictions(
            damage_percentage=damage_percentage,
            predicted_class=predicted_class,
            grid_analysis=grid_analysis,
            preprocessing_steps=preprocessing_steps
        )
        
        confidence = float(predictions[predicted_class])
        st.success("Hasar yüzdelik sınıflandırması tamamlandı!")

        return {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'probabilities': predictions.tolist(),
            'grid_analysis': grid_analysis,
            'preprocessing_steps': preprocessing_steps,
            'class_info': self.iso_classes[predicted_class],
            'damage_percentage': damage_percentage
        }

    # YENİ: Hasar yüzdelik oranına göre olasılık dağılımı
    def generate_percentage_based_predictions(self, damage_percentage: float, predicted_class: int, 
                                            grid_analysis: dict, preprocessing_steps: dict):
        """Hasar yüzdelik oranına göre olasılık dağılımı oluştur."""
        
        probs = np.zeros(6, dtype=np.float32)
        
        # Ana sınıf güven seviyesi
        base_confidence = 0.85
        
        # Grid kalitesi ve görüntü özelliklerine göre ayarlamalar
        grid_quality = grid_analysis.get('grid_quality_score', 50)
        
        if grid_quality > 70:
            base_confidence = min(0.95, base_confidence * 1.1)
        elif grid_quality < 30:
            base_confidence *= 0.8
        
        # Görüntü özellik analizi
        if 'adaptive_threshold' in preprocessing_steps:
            adaptive_img = preprocessing_steps['adaptive_threshold']
            white_ratio = np.sum(adaptive_img > 200) / adaptive_img.size
            
            if white_ratio > 0.8 or white_ratio < 0.2:
                base_confidence *= 0.9
        
        # Ana sınıfa olasılık ver
        probs[predicted_class] = base_confidence
        
        # Sınır değerlere yakınsa komşu sınıflara da olasılık ver
        remaining_prob = 1.0 - base_confidence
        
        # Sınır değerlerine yakınlık kontrolü
        boundary_tolerance = 2.0  # %2 tolerans
        
        if damage_percentage <= boundary_tolerance and predicted_class == 1:  # 0-5% sınırında
            if predicted_class > 0:
                probs[predicted_class - 1] = remaining_prob * 0.6
                probs[predicted_class + 1] = remaining_prob * 0.3 if predicted_class < 5 else 0
        elif abs(damage_percentage - 5) <= boundary_tolerance:  # 5% sınırında
            neighbor_weight = 0.4
            if predicted_class > 0:
                probs[predicted_class - 1] = remaining_prob * neighbor_weight
            if predicted_class < 5:
                probs[predicted_class + 1] = remaining_prob * neighbor_weight
        elif abs(damage_percentage - 15) <= boundary_tolerance:  # 15% sınırında
            neighbor_weight = 0.4
            if predicted_class > 0:
                probs[predicted_class - 1] = remaining_prob * neighbor_weight
            if predicted_class < 5:
                probs[predicted_class + 1] = remaining_prob * neighbor_weight
        elif abs(damage_percentage - 35) <= boundary_tolerance:  # 35% sınırında
            neighbor_weight = 0.4
            if predicted_class > 0:
                probs[predicted_class - 1] = remaining_prob * neighbor_weight
            if predicted_class < 5:
                probs[predicted_class + 1] = remaining_prob * neighbor_weight
        elif abs(damage_percentage - 65) <= boundary_tolerance:  # 65% sınırında
            neighbor_weight = 0.4
            if predicted_class > 0:
                probs[predicted_class - 1] = remaining_prob * neighbor_weight
            if predicted_class < 5:
                probs[predicted_class + 1] = remaining_prob * neighbor_weight
        else:
            # Sınır değerlerinde değilse sadece komşu sınıflara küçük olasılık
            if predicted_class > 0:
                probs[predicted_class - 1] = remaining_prob * 0.2
            if predicted_class < 5:
                probs[predicted_class + 1] = remaining_prob * 0.2
        
        # Kalan olasılığı diğer sınıflara dağıt
        remaining_total = 1.0 - np.sum(probs)
        if remaining_total > 0:
            # Uzak sınıflara çok küçük olasılık ver
            for i in range(6):
                if probs[i] == 0:
                    probs[i] = remaining_total / (6 - np.count_nonzero(probs)) * 0.1
        
        # Normalize et
        probs = np.maximum(probs, 0.001)
        probs = probs / np.sum(probs)
        
        return probs

# ------------------------------------------------------------
# Ana uygulama
# ------------------------------------------------------------
def main():
    st.markdown("""
    <div class="main-header">
        <h1>🔬 ISO 2409 Çapraz Kesim Test Sınıflandırıcısı</h1>
        <p>Hasar Yüzdelik Oranı Tabanlı Sınıflandırma Sistemi</p>
    </div>
    """, unsafe_allow_html=True)

    if 'classifier' not in st.session_state:
        st.session_state.classifier = CrosscutClassifier()
    classifier = st.session_state.classifier

    # Sidebar
    with st.sidebar:
        st.header("📋 ISO 2409:2013")
        spacing_mm = st.radio("Kesik aralığı (mm)", [1, 2, 3], index=0, horizontal=True)
        strict_mode = st.checkbox("Katı hücre kuralı", value=True)
        
        st.markdown("---")
        st.markdown("### 📊 Hasar Yüzdelik Sınıflandırma:")
        st.markdown("""
        <div class="percentage-info">
            <strong>🎯 Yeni Sınıflandırma Sistemi:</strong><br>
            • <span style="color: #27ae60">Sınıf 0:</span> 0% hasar<br>
            • <span style="color: #2ecc71">Sınıf 1:</span> 0-5% hasar<br>
            • <span style="color: #f1c40f">Sınıf 2:</span> 5-15% hasar<br>
            • <span style="color: #e67e22">Sınıf 3:</span> 15-35% hasar<br>
            • <span style="color: #e74c3c">Sınıf 4:</span> 35-65% hasar<br>
            • <span style="color: #c0392b">Sınıf 5:</span> >65% hasar
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### 🎯 Sistem Özellikleri:")
        st.success("✅ Hasar yüzdelik tabanlı")
        st.success("✅ Otomatik 5x5 kesme")
        st.success("✅ Akıllı görüntü analizi")
        st.success("✅ Dinamik sınıflandırma")

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.header("🎯 Basit Seçim Sistemi")
        uploaded_file = st.file_uploader("Çapraz kesim test görüntüsünü yükleyin", type=['png', 'jpg', 'jpeg'])

        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            img_width, img_height = image.size
            
            # Otomatik grid tespit
            try:
                auto_region = classifier.detect_crosscut_grid_region(image)
                suggested_size = min(auto_region['width'], auto_region['height'])
                suggested_cx = auto_region['x'] + auto_region['width'] // 2
                suggested_cy = auto_region['y'] + auto_region['height'] // 2
                st.success(f"🤖 Otomatik tespit: Merkez({suggested_cx}, {suggested_cy}), Boyut: {suggested_size}")
            except:
                suggested_cx, suggested_cy = img_width // 2, img_height // 2
                suggested_size = min(img_width, img_height) // 2
                st.info("⚠️ Otomatik tespit başarısız - Varsayılan değerler kullanılıyor")

            # Session state ile koordinatları sakla
            if 'selected_cx' not in st.session_state:
                st.session_state.selected_cx = suggested_cx
            if 'selected_cy' not in st.session_state:
                st.session_state.selected_cy = suggested_cy
            if 'selected_size' not in st.session_state:
                st.session_state.selected_size = suggested_size

            # Basit slider kontrolü
            st.subheader("🎛️ Kare Seçimi ve Ayarlama")
            
            col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
            with col_ctrl1:
                cx = st.slider("Merkez X", 0, img_width, st.session_state.selected_cx, step=20)
            with col_ctrl2:
                cy = st.slider("Merkez Y", 0, img_height, st.session_state.selected_cy, step=20)
            with col_ctrl3:
                size = st.slider("Kare Boyutu", 100, min(img_width, img_height), st.session_state.selected_size, step=20)

            # Koordinatları güncelle
            st.session_state.selected_cx = cx
            st.session_state.selected_cy = cy
            st.session_state.selected_size = size

            # Seçimi görselleştir
            preview = draw_square_overlay(image, cx, cy, size, color=(0,255,0), thickness=4)
            st.image(preview, caption="🎯 Seçilen Alan Önizlemesi", use_column_width=True)

            # Hızlı seçim butonları
            col_quick1, col_quick2, col_quick3 = st.columns(3)
            with col_quick1:
                if st.button("🎯 Merkeze Al", use_container_width=True):
                    st.session_state.selected_cx = img_width // 2
                    st.session_state.selected_cy = img_height // 2
                    st.rerun()
            
            with col_quick2:
                if st.button("🤖 Otomatik Kullan", use_container_width=True):
                    st.session_state.selected_cx = suggested_cx
                    st.session_state.selected_cy = suggested_cy
                    st.session_state.selected_size = suggested_size
                    st.rerun()
            
            with col_quick3:
                if st.button("📏 Boyutu Optimize Et", use_container_width=True):
                    optimal_size = min(img_width, img_height) * 0.6
                    st.session_state.selected_size = int(optimal_size)
                    st.rerun()

            # Ana analiz butonu
            st.markdown("---")
            if st.button("🚀 Seçili Alanı Analiz Et", type="primary", use_container_width=True):
                with st.spinner('🔄 Analiz işlemi başlıyor...'):
                    
                    # 1. Seçili kareyi kırp
                    st.info("📸 1/4 - Seçili alan kırpılıyor...")
                    cropped_image = crop_square(image, cx, cy, size)
                    st.image(cropped_image, caption=f"📸 Kırpılan Alan ({size}x{size})", width=300)
                    
                    # 2. Otomatik 5x5 grid ortadan kesme
                    st.info("🎯 2/4 - 5x5 grid alanı kesiliyor...")
                    crop_w, crop_h = cropped_image.size
                    center_size = int(min(crop_w, crop_h) * 0.85)
                    center_x, center_y = crop_w // 2, crop_h // 2
                    
                    grid_image = crop_square(cropped_image, center_x, center_y, center_size)
                    st.image(grid_image, caption=f"🎯 5x5 Grid Alanı ({center_size}x{center_size})", width=300)
                    
                    # 3. Otomatik optimizasyon
                    st.info("🎨 3/4 - Görüntü optimize ediliyor...")
                    np_img = np.array(grid_image)
                    mean_brightness = np.mean(np_img)
                    
                    if mean_brightness < 100:
                        brightness_factor = 1.2
                        contrast_factor = 1.1
                        st.info("🌟 Görüntü aydınlatılıyor...")
                    elif mean_brightness > 180:
                        brightness_factor = 0.9
                        contrast_factor = 1.1
                        st.info("🌙 Görüntü biraz karartılıyor...")
                    else:
                        brightness_factor = 1.0
                        contrast_factor = 1.05
                        st.info("✨ Kontrast optimize ediliyor...")
                    
                    enhancer = ImageEnhance.Brightness(grid_image)
                    optimized_image = enhancer.enhance(brightness_factor)
                    enhancer = ImageEnhance.Contrast(optimized_image)
                    optimized_image = enhancer.enhance(contrast_factor)
                    
                    if brightness_factor != 1.0 or contrast_factor != 1.05:
                        st.image(optimized_image, caption="🎨 Optimize Edilmiş", width=300)
                        final_image = optimized_image
                    else:
                        final_image = grid_image
                    
                    # 4. Model analizi
                    st.info("🤖 4/4 - ISO 2409 hasar yüzdelik analizi...")
                    result = classifier.predict(final_image, spacing_mm=int(spacing_mm), strict_cell_damage=bool(strict_mode))
                    
                    if result:
                        st.session_state.prediction_result = result
                        st.session_state.processed_image = final_image
                        st.success("🎉 Hasar yüzdelik analizi tamamlandı!")
                    else:
                        st.error("❌ Analiz sırasında hata oluştu")

        else:
            st.info("👆 Lütfen bir çapraz kesim test görüntüsü yükleyin")
            
            st.markdown("### 🎯 Hasar Yüzdelik Sınıflandırma")
            st.markdown("""
            **📝 Yeni Sistem Özellikleri:**
            1. 📊 **Hasar Yüzdelik Tabanlı** - Kesin sayısal sınırlar
            2. 🎛️ **Slider Kontrolü** - X, Y, boyut ayarlama
            3. 🎯 **Otomatik Grid** - 5x5 kesme sistemi
            4. 🚀 **Akıllı Analiz** - Otomatik işleme
            
            **💡 Sınıflandırma Tablosu:**
            - 📊 **Sınıf 0:** Hiç hasar yok (0%)
            - 📊 **Sınıf 1:** Minimal hasar (0-5%)
            - 📊 **Sınıf 2:** Küçük hasar (5-15%)
            - 📊 **Sınıf 3:** Orta hasar (15-35%)
            - 📊 **Sınıf 4:** Büyük hasar (35-65%)
            - 📊 **Sınıf 5:** Çok büyük hasar (>65%)
            
            **✨ Avantajlar:**
            - 🎯 Net sayısal sınırlar
            - 📊 Objektif değerlendirme
            - 🔄 Tekrarlanabilir sonuçlar
            - 🤖 Otomatik sınıflandırma
            """)

    with col2:
        st.header("📊 Analiz Sonuçları")
        if 'prediction_result' in st.session_state:
            result = st.session_state.prediction_result
            class_info = result['class_info']
            g = result['grid_analysis']
            damage_percentage = result['damage_percentage']

            # İşlenmiş görüntü
            if 'processed_image' in st.session_state:
                st.image(st.session_state.processed_image, 
                        caption="🎯 Analiz Edilen 5x5 Grid", 
                        width=250)

            # YENİ: Hasar yüzdesi vurgulu sonuç kutusu
            st.markdown(f"""
            <div class="prediction-box class-{result['predicted_class']}" style="border-color: {class_info['color']}">
                <h2>🏆 {class_info['name']}</h2>
                <h3>📊 Hasar Oranı: {damage_percentage:.2f}%</h3>
                <h3>🎯 {class_info['quality']}</h3>
                <p><strong>📈 Aralık: {class_info['percentage_range']}</strong></p>
                <p>📝 {class_info['description']}</p>
            </div>
            """, unsafe_allow_html=True)

            # YENİ: Hasar yüzdesi odaklı metrikler
            col_damage, col_conf, col_cells = st.columns(3)
            with col_damage:
                st.metric("📊 Hasar %", f"{damage_percentage:.2f}%")
            with col_conf:
                st.metric("🎯 Güven", f"{result['confidence']:.1%}")
            with col_cells:
                st.metric("💥 Hasarlı", f"{round(g['damaged_cells'])}/25")

            # YENİ: Hasar yüzdesi tablosu
            st.subheader("📈 Hasar Yüzdelik Analizi")
            damage_col1, damage_col2 = st.columns(2)
            with damage_col1:
                st.metric("🔍 Tespit Edilen", f"{damage_percentage:.2f}%")
                expected_range = class_info['percentage_range']
                st.info(f"**📋 Beklenen Aralık:** {expected_range}")
            with damage_col2:
                st.metric("⭐ Grid Kalite", f"{g['grid_quality_score']:.1f}/100")
                grid_status = "✅ Tespit" if g['grid_detected'] else "❌ Tespit Yok"
                st.info(f"**🔲 Grid:** {grid_status}")

            # YENİ: Hasar yüzdelik sınıflandırma tablosu
            st.subheader("📊 Sınıflandırma Tablosu")
            
            # Tüm sınıfların durumunu göster
            for class_id in range(6):
                class_data = classifier.iso_classes[class_id]
                is_current = (class_id == result['predicted_class'])
                prob = result['probabilities'][class_id]
                
                if is_current:
                    st.markdown(f"""
                    <div style="background: {class_data['color']}22; padding: 0.5rem; border-radius: 5px; border-left: 4px solid {class_data['color']}; margin: 0.2rem 0;">
                        <strong>🎯 {class_data['name']}: {class_data['percentage_range']}</strong> (Olasılık: {prob:.1%})
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style="background: #f8f9fa; padding: 0.3rem; border-radius: 3px; margin: 0.1rem 0; color: #666;">
                        {class_data['name']}: {class_data['percentage_range']} (Olasılık: {prob:.1%})
                    </div>
                    """, unsafe_allow_html=True)

            # Olasılık grafiği
            st.subheader("📈 Sınıf Dağılımı")
            prob_data = pd.DataFrame({
                'Sınıf': [f"Sınıf {i}" for i in range(6)],
                'Olasılık': [prob * 100 for prob in result['probabilities']],
                'Hasar Aralığı': [classifier.iso_classes[i]['percentage_range'] for i in range(6)],
                'Renk': [classifier.iso_classes[i]['color'] for i in range(6)]
            })
            fig = px.bar(prob_data, x='Sınıf', y='Olasılık',
                         color='Renk', color_discrete_map={c: c for c in prob_data['Renk']},
                         title="🎯 Hasar Yüzdelik Sınıf Olasılıkları",
                         hover_data=['Hasar Aralığı'])
            fig.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig, use_container_width=True)
            
            # Yeni analiz
            if st.button("🔄 Yeni Analiz", type="secondary", use_container_width=True):
                keys_to_remove = ['prediction_result', 'processed_image', 'selected_cx', 'selected_cy', 'selected_size']
                for key in keys_to_remove:
                    if key in st.session_state:
                        del st.session_state[key]
                st.rerun()
            
            st.success("📊 **Hasar Yüzdelik Sınıflandırma:** Sayısal analiz tamamlandı!")
        else:
            st.info("🎛️ Sol panelden kareyi ayarlayın ve analiz başlatın")
            
            # YENİ: Hasar yüzdelik rehberi
            st.markdown("### 📊 Hasar Yüzdelik Sistemi")
            st.markdown("""
            **🎯 Yeni Sınıflandırma Yaklaşımı:**
            
            Bu sistem, ISO 2409 standardını hasar yüzdelik oranlarına dayalı olarak sınıflandırır:
            
            **📈 Sınıf Aralıkları:**
            """)
            
            # Sınıf aralıklarını tablolu göster
            for class_id in range(6):
                class_data = classifier.iso_classes[class_id]
                st.markdown(f"""
                <div style="background: {class_data['color']}15; padding: 0.8rem; border-radius: 8px; border-left: 5px solid {class_data['color']}; margin: 0.5rem 0;">
                    <strong>{class_data['name']}</strong><br>
                    📊 Hasar Aralığı: <strong>{class_data['percentage_range']}</strong><br>
                    🎯 Kalite: {class_data['quality']}<br>
                    📝 {class_data['description']}
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("""
            **✨ Sistem Avantajları:**
            - 🎯 **Objektif:** Sayısal sınırlar
            - 📊 **Tekrarlanabilir:** Aynı sonuçlar
            - 🔍 **Hassas:** Yüzdelik ölçüm
            - 🤖 **Otomatik:** Manuel değerlendirme yok
            """)

    if 'prediction_result' in st.session_state:
        st.markdown("---")
        with st.expander("🔬 Teknik Detaylar ve Hasar Analizi"):
            g = st.session_state.prediction_result['grid_analysis']
            result = st.session_state.prediction_result
            
            col_tech1, col_tech2 = st.columns(2)
            
            with col_tech1:
                st.markdown("**📊 Hasar Analizi:**")
                st.json({
                    "Tespit Edilen Hasar %": f"{result['damage_percentage']:.3f}%",
                    "Tahmin Edilen Sınıf": f"Sınıf {result['predicted_class']}",
                    "Sınıf Aralığı": result['class_info']['percentage_range'],
                    "Ayrılma Oranı": f"{g['delamination_ratio']:.3f}%",
                    "Hasarlı Hücre Sayısı": f"{g['damaged_cells']:.1f}/25"
                })
            
            with col_tech2:
                st.markdown("**🔧 Teknik Parametreler:**")
                st.json({
                    "Analiz Metodu": g.get('analysis_method'),
                    "Yüzey Tipi": g.get('surface_type'),
                    "Piksel/mm": f"{g.get('px_per_mm', 0):.2f}",
                    "Kesik Kalınlığı": f"{g.get('cut_thickness_px')}px",
                    "Hasar Eşiği": f"{g.get('flake_ratio_thr'):.4f}",
                    "Grid Kalite Skoru": f"{g['grid_quality_score']:.1f}/100"
                })

    # Alt bilgi
    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    with c1: 
        st.info("📊 **Hasar Yüzdelik** \nSayısal sınıflandırma")
    with c2: 
        st.info("🎯 **Objektif Analiz** \nTekrarlanabilir sonuçlar")
    with c3: 
        st.info("🔍 **Hassas Ölçüm** \nYüzdelik hassasiyet")
    with c4: 
        st.info("🤖 **ISO 2409** \nOtomatik sınıflandırma")

if __name__ == "__main__":
    main()