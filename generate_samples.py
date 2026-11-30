import os
import random
from PIL import Image, ImageDraw, ImageFilter

def create_sample_images(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Healthy Sample 1 (Normal firm dropping with white uric acid cap on straw/litter)
    img = Image.new("RGB", (300, 300), color=(195, 175, 140)) # straw litter background
    draw = ImageDraw.Draw(img)
    # Add litter texture
    for _ in range(120):
        x1 = random.randint(0, 300)
        y1 = random.randint(0, 300)
        draw.line([(x1, y1), (x1 + random.randint(-20, 20), y1 + random.randint(-10, 10))], fill=(160, 140, 105), width=2)
    # Main firm dropping (brownish/dark olive green)
    draw.ellipse([90, 100, 210, 190], fill=(70, 75, 50))
    draw.ellipse([110, 110, 190, 175], fill=(55, 60, 40))
    # White urate cap (normal poultry uric acid)
    draw.polygon([(140, 95), (175, 100), (165, 130), (135, 120)], fill=(245, 245, 240))
    draw.ellipse([135, 95, 170, 125], fill=(240, 242, 238))
    img = img.filter(ImageFilter.GaussianBlur(radius=0.7))
    img.save(os.path.join(output_dir, "sample_healthy_1.jpg"), quality=92)
    
    # 2. Healthy Sample 2 (Another variation of healthy dropping)
    img2 = Image.new("RGB", (300, 300), color=(180, 165, 135))
    draw2 = ImageDraw.Draw(img2)
    for _ in range(100):
        x1 = random.randint(0, 300)
        y1 = random.randint(0, 300)
        draw2.line([(x1, y1), (x1 + random.randint(-15, 15), y1 + random.randint(-8, 8))], fill=(145, 130, 95), width=2)
    draw2.ellipse([100, 110, 200, 180], fill=(65, 70, 48))
    draw2.ellipse([130, 105, 165, 130], fill=(242, 244, 240))
    img2 = img2.filter(ImageFilter.GaussianBlur(radius=0.7))
    img2.save(os.path.join(output_dir, "sample_healthy_2.jpg"), quality=92)

    # 3. Unhealthy Sample 1 (Coccidiosis: reddish bloody streaks, loose consistency)
    img3 = Image.new("RGB", (300, 300), color=(190, 170, 135))
    draw3 = ImageDraw.Draw(img3)
    for _ in range(80):
        x1 = random.randint(0, 300)
        y1 = random.randint(0, 300)
        draw3.line([(x1, y1), (x1 + random.randint(-15, 15), y1 + random.randint(-8, 8))], fill=(150, 135, 100), width=2)
    # Loose watery pool
    draw3.ellipse([70, 80, 230, 220], fill=(130, 85, 70))
    # Bloody red streaks typical of Eimeria (Coccidiosis)
    draw3.line([(90, 140), (140, 170), (190, 150), (210, 180)], fill=(185, 30, 30), width=6)
    draw3.ellipse([110, 120, 160, 160], fill=(160, 25, 25))
    draw3.ellipse([145, 135, 195, 175], fill=(140, 20, 20))
    draw3.line([(120, 110), (160, 140)], fill=(200, 40, 40), width=4)
    img3 = img3.filter(ImageFilter.GaussianBlur(radius=0.8))
    img3.save(os.path.join(output_dir, "sample_unhealthy_coccidiosis.jpg"), quality=92)

    # 4. Unhealthy Sample 2 (Salmonella / Enteritis: yellowish greenish watery diarrhea)
    img4 = Image.new("RGB", (300, 300), color=(185, 170, 140))
    draw4 = ImageDraw.Draw(img4)
    for _ in range(80):
        x1 = random.randint(0, 300)
        y1 = random.randint(0, 300)
        draw4.line([(x1, y1), (x1 + random.randint(-15, 15), y1 + random.randint(-8, 8))], fill=(150, 135, 100), width=2)
    # Watery yellowish green splatter
    draw4.ellipse([60, 70, 240, 230], fill=(160, 150, 60))
    draw4.ellipse([90, 100, 210, 200], fill=(140, 135, 45))
    draw4.ellipse([110, 120, 180, 170], fill=(110, 120, 35))
    draw4.line([(80, 150), (130, 180), (220, 140)], fill=(180, 170, 50), width=5)
    img4 = img4.filter(ImageFilter.GaussianBlur(radius=0.8))
    img4.save(os.path.join(output_dir, "sample_unhealthy_salmonella.jpg"), quality=92)
    
    print("Generated 4 realistic sample images in", output_dir)

if __name__ == "__main__":
    create_sample_images(r"C:\Users\HYPE AMD\.gemini\antigravity\scratch\vitpoultry\web_app\static\sample_images")
