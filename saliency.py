# Jakub Dziurka 2026
# saliency.py
# Aplikacja do wykrywania obszarów istotności (saliency detection)
# oraz zastosowania efektu portretowego (rozmycie tła) w obrazach używając OpenCV.

import cv2
import numpy as np
import sys
import os

class PortraitModeProcessor:
    def __init__(self):
        self.original_image = None
        self.saliency_map = None
        self.binary_mask = None
        self.result_image = None
        
        # Parametry do dostrojenia
        self.blur_strength = 45 # Siła rozmycia tła (dla GaussianBlur)
        self.threshold_value = 128 # Próg binaryzacji ( Piksele o wartości saliency > 128 będą uznane za pierwszy plan (50% progu))
        self.morphology_size = 15 # Rozmiar operacji morfologicznych -> Większa wartość = większe wypełnione dziury i usunięty szum, ale też utrata szczegółów.
        self.feather_amount = 25 # Wygładzenie krawędzi maski

        # Algorytm Spectral Residual z OpenCV
        self.saliency_detector = cv2.saliency.StaticSaliencySpectralResidual_create()
    
    def load_image(self, image_path):
        """Wczytaj obraz"""
        self.original_image = cv2.imread(image_path)
        if self.original_image is None:
            print(f"Błąd: Nie można wczytać obrazu: {image_path}")
            return False
        
        return True
    
    def resize_for_saliency(self, image, target_width=256):
        """Zmień rozmiar obrazu do szerokości docelowej, zachowując proporcje"""
        h, w = image.shape[:2]
        scale = target_width / w
        target_height = int(h * scale)

        resized = cv2.resize(
            image,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA
        )

        return resized
    
    def detect_saliency(self):
        """Wykryj obszary istotne (saliency detection) - metoda 'primitywna'"""
        # Zamiana na skalę szarości
        gray = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)
        
        # Obliczenie średniej jasności (średnia arytmetyczna) obrazu
        mean_val = np.mean(gray)
        
        # Prosta istotność: |piksel - średnia jasność|
        self.saliency_map = np.abs(gray.astype(np.float32) - mean_val).astype(np.uint8)
        
        # Normalizacja mapy saliency do zakresu 0-255
        cv2.normalize(self.saliency_map, self.saliency_map, 0, 255, cv2.NORM_MINMAX)
        
        return True
    
    def detect_saliency_Spectral_Residual(self):
        """Wykryj obszary istotne - metoda Spectral Residual"""
        # Wywołanie algorytmu Spectral Residual z OpenCV
        # computeSaliency zwraca (success, saliency_map)

        small = self.resize_for_saliency(self.original_image, 256)

        success, saliency_small = self.saliency_detector.computeSaliency(small)
        
        if not success:
            print("Błąd: Nie udało się obliczyć mapy saliency!")
            return False
        
        # Konwertujemy na uint8 [0, 255]
        self.saliency_map = (saliency_small * 255).astype(np.uint8)

        self.saliency_map = cv2.resize(self.saliency_map, (self.original_image.shape[1], self.original_image.shape[0]), interpolation=cv2.INTER_LINEAR)

        # img = cv2.resize(self.original_image, (WIDTH, WIDTH*self.original_image.shape[0]//self.original_image.shape[1]))
        
        # Transformata Fouriera
        # c = cv2.dft(np.float32(img), flags = cv2.DFT_COMPLEX_OUTPUT)

        # Amplituda widma
        # mag = np.sqrt(c[:,:,0]**2 + c[:,:,1]**2)

        # Spectral Residual - usunięcie średniej lokalnej z logarytmu amplitudy
        # spectralResidual = np.exp(np.log(mag) - cv2.boxFilter(np.log(mag), -1, (3,3)))

        # Zachowanie fazy
        # c[:,:,0] = c[:,:,0] * spectralResidual / mag
        # c[:,:,1] = c[:,:,1] * spectralResidual / mag

        # Odwrócona transformata Fouriera
        # c = cv2.dft(c, flags=(cv2.DFT_INVERSE | cv2.DFT_SCALE))
        # mag = c[:,:,0]**2 + c[:,:,1]**2
        # cv2.normalize(cv2.GaussianBlur(mag,(9,9),3,3), mag, 0., 1., cv2.NORM_MINMAX)

        # self.saliency_detector = mag

        return True
    
    def create_binary_mask(self):
        """Utwórz maskę binarną z mapy saliency"""
        # Binaryzacja mapy saliency
        _, self.binary_mask = cv2.threshold(self.saliency_map, self.threshold_value, 255, cv2.THRESH_BINARY)
        
        # Jądro eliptyczne dla operacji morfologicznych
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.morphology_size, self.morphology_size))
        
        # Zamknięcie morfologiczne (usuwa dziury)
        self.binary_mask = cv2.morphologyEx(self.binary_mask, cv2.MORPH_CLOSE, kernel)
        
        # Otwarcie morfologiczne (usuwa szum)
        self.binary_mask = cv2.morphologyEx(self.binary_mask, cv2.MORPH_OPEN, kernel)
        
        # Dodatkowe rozmycie maski dla płynniejszych przejść
        ksize = self.feather_amount

        if ksize % 2 == 0:
            ksize += 1

        self.binary_mask = cv2.GaussianBlur(self.binary_mask, (ksize, ksize), 0)
        
    
    def apply_portrait_effect(self):
        """Zastosuj efekt rozmycia tła"""
        # Rozmyj całe tło
        ksize = self.blur_strength

        if ksize % 2 == 0:
            ksize += 1

        blurred_background = cv2.GaussianBlur(self.original_image, (ksize, ksize), 0)
        
        # Konwersja maski do 3-kanałowej i normalizacja do zakresu 0-1
        mask_3channel = cv2.cvtColor(self.binary_mask, cv2.COLOR_GRAY2BGR)
        mask_3channel = mask_3channel.astype(np.float32) / 255.0
        
        # Konwersja obrazów do float
        original_float = self.original_image.astype(np.float32)
        blurred_float = blurred_background.astype(np.float32)
        
        # Łączenie: wynik = oryginał * maska + tło_rozmyte * (1 - maska)
        self.result_image = (original_float * mask_3channel + blurred_float * (1.0 - mask_3channel))
        
        # Konwersja z powrotem do uint8
        self.result_image = self.result_image.astype(np.uint8)
        
    
    def process_image(self, use_advanced=False):
        """Przetwórz obraz z domyślnymi parametrami"""
        if use_advanced:
            if not self.detect_saliency_Spectral_Residual():
                return False
        else:
            if not self.detect_saliency():
                return False
        
        self.create_binary_mask()
        self.apply_portrait_effect()
        return True
    
    def get_saliency_heatmap(self):
        """Wizualizacja mapy saliency jako heatmapy"""
        heatmap = cv2.applyColorMap(self.saliency_map, cv2.COLORMAP_JET)
        return heatmap
    
    def save_results(self, output_dir="output"):
        """Zapisz wyniki"""
        # Utwórz katalog wyjściowy
        os.makedirs(output_dir, exist_ok=True)
        
        cv2.imwrite(f"{output_dir}/01_original.jpg", self.original_image)
        cv2.imwrite(f"{output_dir}/02_saliency_map.jpg", self.saliency_map)
        cv2.imwrite(f"{output_dir}/03_saliency_heatmap.jpg", self.get_saliency_heatmap())
        cv2.imwrite(f"{output_dir}/04_binary_mask.jpg", self.binary_mask)
        cv2.imwrite(f"{output_dir}/05_final_result.jpg", self.result_image)
        
    
    def display_results(self):
        """Wyświetl wyniki"""
        cv2.namedWindow("Oryginalny obraz", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Mapa Saliency", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Heatmap Saliency", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Overlay Saliency", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Maska binarna", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Efekt portretowy", cv2.WINDOW_NORMAL)
        
        cv2.imshow("Oryginalny obraz", self.original_image)
        cv2.imshow("Mapa Saliency", self.saliency_map)
        cv2.imshow("Heatmap Saliency", self.get_saliency_heatmap())
        cv2.imshow("Maska binarna", self.binary_mask)
        cv2.imshow("Efekt portretowy", self.result_image)
        
        print("\nNaciśnij ESC lub 'q' aby zamknąć okna...")
        
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key == 27 or key == ord('q'):  # ESC lub 'q'
                break
        
        cv2.destroyAllWindows()
    
    def interactive_mode(self):
        """Tryb interaktywny z suwakami"""
        window_name = "Tryb interaktywny - Efekt portretowy"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        # Tworzenie suwaków
        cv2.createTrackbar("Rozmycie", window_name, self.blur_strength, 99, self._on_blur_change)
        cv2.createTrackbar("Prog", window_name, self.threshold_value, 255, self._on_threshold_change)
        cv2.createTrackbar("Morfologia", window_name, self.morphology_size, 50, self._on_morphology_change)
        cv2.createTrackbar("Wygladzenie", window_name, self.feather_amount, 50, self._on_feather_change)
        
        print("\nTryb interaktywny uruchomiony.")
        print("Użyj suwaków aby dostroić parametry.")
        print("Naciśnij 's' aby zapisać, ESC lub 'q' aby wyjść.")
        
        while True:
            # Przetworz z aktualnymi parametrami
            self.create_binary_mask()
            self.apply_portrait_effect()
            
            # Wyświetl wynik
            cv2.imshow(window_name, self.result_image)
            
            key = cv2.waitKey(30) & 0xFF
            if key == 27 or key == ord('q'):  # ESC lub 'q'
                break
            elif key == ord('s'):
                self.save_results()
                print("Wyniki zapisane!")
        
        cv2.destroyAllWindows()
    
    # Callbacki dla trackbarów
    def _on_blur_change(self, value):
        self.blur_strength = value if value % 2 == 1 else value + 1
        if self.blur_strength < 1:
            self.blur_strength = 1
    
    def _on_threshold_change(self, value):
        self.threshold_value = value
    
    def _on_morphology_change(self, value):
        self.morphology_size = max(1, value)
    
    def _on_feather_change(self, value):
        self.feather_amount = value if value % 2 == 1 else value + 1
        if self.feather_amount < 1:
            self.feather_amount = 1


def display_menu():
    """Wyświetl menu"""
    print("\n SALIENCY DETECTION - PORTRAIT MODE ")
    print("1. Tryb automatyczny - metoda podstawowa (średnia jasność)")
    print("2. Tryb automatyczny - metoda z OpenCV (Spectral Residual)")
    print("3. Tryb interaktywny - metoda podstawowa")
    print("4. Tryb interaktywny - metoda zaawansowana")
    print("5. Wyjście")
    return input("Wybierz opcję: ")


def main():
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = input("Podaj ścieżkę do obrazu: ")
    
    processor = PortraitModeProcessor()
    
    # Wczytaj obraz
    if not processor.load_image(image_path):
        return -1
    
    # Menu
    choice = display_menu()
    
    if choice == '1':
        # Tryb automatyczny - podstawowy
        print("\nPrzetwarzanie w trybie automatycznym (podstawowa metoda)...")
        if processor.process_image(use_advanced=False):
            processor.save_results()
            processor.display_results()
    
    elif choice == '2':
        # Tryb automatyczny - zaawansowany
        print("\nPrzetwarzanie w trybie automatycznym (Spectral Residual)...")
        if processor.process_image(use_advanced=True):
            processor.save_results()
            processor.display_results()
    
    elif choice == '3':
        # Tryb interaktywny - podstawowy
        print("\nUruchamianie trybu interaktywnego (podstawowa metoda)...")
        if processor.detect_saliency():
            processor.interactive_mode()
    
    elif choice == '4':
        # Tryb interaktywny - zaawansowany
        print("\nUruchamianie trybu interaktywnego (Spectral Residual)...")
        if processor.detect_saliency_Spectral_Residual():
            processor.interactive_mode()
    
    elif choice == '5':
        print("Do widzenia!")
        return 0
    
    else:
        print("Nieprawidłowa opcja!")
        return -1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())