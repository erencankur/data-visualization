# TensorFlow ile 3D Veri Görselleştirme ve Derin Öğrenme

Bu proje, TensorFlow kullanarak karmaşık bir derin öğrenme modeli oluşturur ve çeşitli ileri görselleştirme teknikleriyle sonuçları gösterir.

## Özellikler

- 3D spiral veri oluşturma
- Residual bağlantılar içeren gelişmiş bir derin öğrenme ağı
- t-SNE boyut indirgeme ve görselleştirme
- Katman aktivasyonlarının görselleştirmesi
- 3D veri görselleştirme ve animasyon
- Eğitim metriklerinin detaylı gösterimi
- Sınıflandırma sonuçlarının analizi

## Kurulum

Gerekli kütüphaneleri yüklemek için:

```bash
pip install -r requirements.txt
```

## Kullanım

Programı çalıştırmak için:

```bash
python deep_learning_visualization.py
```

## Üretilen Görseller

Kodun çalışması sonucunda aşağıdaki görseller üretilir:

- `orijinal_veri_3d.png` - Orijinal 3D verinin görselleştirmesi
- `tsne_veri_gorunumu.png` - t-SNE ile veri görünümü
- `egitim_metrikleri.png` - Eğitim doğruluk ve kayıp grafikleri
- `siniflandirma_sonuclari_3d.png` - Model tahminleri ile 3D veri
- `tsne_tahminler.png` - t-SNE ile tahminlerin görselleştirmesi
- `katman_aktivasyonlari.png` - Ağ katmanlarının aktivasyon haritaları
- `3d_veri_animasyonu.gif` - 3D verinin dönen animasyonu
- `karmasiklik_matrisi.png` - Sınıflandırma sonuçlarının karmaşıklık matrisi

## Teknik Detaylar

### Model Mimarisi

- Giriş katmanı
- 512, 256, 128, 64 ve 32 nöronlu gizli katmanlar
- Residual bağlantılar
- Dropout ve BatchNormalization katmanları
- 3 sınıflı çıkış katmanı

### Veri Seti

- 5000 adet sentetik 3D spiral veri noktası
- 3 farklı sınıf
- Kontrollü gürültü ekleme 