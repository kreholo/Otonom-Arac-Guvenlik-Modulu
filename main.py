import math

# --- KATMAN 1: VERI YAPILARI ---
# Engellerin koordinatlarını ve sınıfını tutan yapı
class Obstacle:
    def __init__(self, x: float, y: float, label: int):
        self._x = x          # private değişken simülasyonu
        self._y = y
        self._label = label  # Sınıf 1 veya Sınıf -1

    # Kapsülleme (Encapsulation) için Getter metotları
    @property
    def x(self) -> float:
        return self._x

    @property
    def y(self) -> float:
        return self._y

    @property
    def label(self) -> int:
        return self._label


# --- KATMAN 2: ORTAM YÖNETİMİ ---
# Otonom aracın bulunduğu ortamı ve veri setini simüle eden sınıf
class Environment:
    def __init__(self):
        self._dataset = []

    def add_obstacle(self, x: float, y: float, label: int):
        self._dataset.append(Obstacle(x, y, label))

    def get_dataset(self) -> list:
        # Sadece okunabilir veri setini döndür
        return self._dataset


# --- KATMAN 3: ALGORİTMA VE MATEMATİK ---
# Maksimum marjinli ayrıştırıcı sınırı bulan SVM Modülü
class SecurityCorridorFinder:
    def __init__(self, learning_rate: float = 0.001, lambda_param: float = 0.01, epochs: int = 2000):
        self._w1 = 0.0
        self._w2 = 0.0
        self._b = 0.0
        self._learning_rate = learning_rate
        self._lambda = lambda_param
        self._epochs = epochs

    # Gradient Descent (Gradyan İnişi) Algoritması
    def calculate_optimum_boundary(self, data: list):
        for _ in range(self._epochs):
            for point in data:
                # Hinge Loss şartı: y_i * (w * x_i + b) >= 1
                margin_condition = point.label * (self._w1 * point.x + self._w2 * point.y + self._b)

                if margin_condition >= 1.0:
                    # Doğru bölgede, sadece ağırlıkları güncelle (koridoru genişlet)
                    self._w1 -= self._learning_rate * (2 * self._lambda * self._w1)
                    self._w2 -= self._learning_rate * (2 * self._lambda * self._w2)
                else:
                    # Yanlış bölgede, hata payını ekleyerek düzelt
                    self._w1 -= self._learning_rate * (2 * self._lambda * self._w1 - point.x * point.label)
                    self._w2 -= self._learning_rate * (2 * self._lambda * self._w2 - point.y * point.label)
                    self._b -= self._learning_rate * (-point.label)

    def print_results(self):
        print("\n================ OTONOM ARAC GUVENLIK MODULU ================")
        print("Optimum Ayristirici Sinir Denklemi (Maksimum Marjin):")
        print(f"({self._w1:.4f}) * X + ({self._w2:.4f}) * Y + ({self._b:.4f}) = 0")
        print("=============================================================")
        
        # Koridor genişliği formülü: 2 / ||w||
        w_magnitude = math.sqrt(self._w1**2 + self._w2**2)
        
        # Sıfıra bölünme hatasını engelle
        if w_magnitude != 0:
            corridor_width = 2.0 / w_magnitude
        else:
            corridor_width = 0.0
            
        print(f"Guvenlik Koridoru Genisligi: {corridor_width:.4f} birim\n")


# --- ANA PROGRAM ---
if __name__ == "__main__":
    env = Environment()

    # 1. Örnek Veri Setini Oluştur
    # Sınıf 1 (Örn: Sol Engeller)
    env.add_obstacle(2.0, 3.0, 1)
    env.add_obstacle(3.0, 3.0, 1)
    env.add_obstacle(2.5, 4.0, 1)
    
    # Sınıf -1 (Örn: Sağ Engeller)
    env.add_obstacle(5.0, 1.0, -1)
    env.add_obstacle(6.0, 2.0, -1)
    env.add_obstacle(5.5, 0.5, -1)

    # 2. Güvenlik Modülünü Başlat ve Çalıştır
    module = SecurityCorridorFinder()
    
    print("Guvenlik koridoru hesaplaniyor (Gradient Descent)...")
    module.calculate_optimum_boundary(env.get_dataset())
    
    # 3. Sonuçları Ekrana Yazdır
    module.print_results()