import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, LSTM, Input, Conv2D, MaxPooling2D, Flatten, BatchNormalization
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
import pandas as pd
from IPython.display import HTML
from tensorflow.keras.utils import plot_model
import io
import matplotlib.cm as cm
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Görsel stilleri ayarla
plt.style.use('dark_background')
sns.set_style("darkgrid")

# Sentetik veri oluştur
def generate_complex_data(n_samples=5000):
    np.random.seed(42)
    
    # 3D spiral veri oluşturma
    theta = np.linspace(0, 4 * np.pi, n_samples)
    z = np.linspace(0, 4, n_samples)
    r = z**2 + 1
    x = r * np.sin(theta) + np.random.normal(0, 0.3, n_samples)
    y = r * np.cos(theta) + np.random.normal(0, 0.3, n_samples)
    
    # Sınıfları oluştur (3 sınıf)
    labels = np.zeros(n_samples)
    labels[n_samples//3:(2*n_samples)//3] = 1
    labels[(2*n_samples)//3:] = 2
    
    # Gürültü ekle
    noise_amount = 0.2
    x += np.random.normal(0, noise_amount, n_samples)
    y += np.random.normal(0, noise_amount, n_samples)
    z += np.random.normal(0, noise_amount, n_samples)
    
    # Veriyi birleştir
    data = np.vstack([x, y, z]).T
    
    return data, labels

# Karmaşık bir derin öğrenme modeli oluştur
def create_advanced_model(input_shape, num_classes=3):
    inputs = Input(shape=input_shape)
    
    # Çoklu Dense katman ağı
    x = Dense(512, activation='relu')(inputs)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    
    # Residual bağlantı için birinci kısım
    x = Dense(128, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    
    # Residual bağlantı için kaydet
    residual = x
    
    # İşlem yapılacak katmanlar
    x = Dense(128, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    
    # Residual bağlantıyı ekle (aynı boyutta olduğu için sorun olmayacak)
    x = tf.keras.layers.add([x, residual])
    x = tf.keras.layers.Activation('relu')(x)
    
    # Son katmanlar
    x = Dense(64, activation='relu')(x)
    x = Dense(32, activation='relu')(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# Eğitim esnasında ağ aktivasyonlarını görselleştirmek için katman çıktılarını alacak model
def create_visualization_model(trained_model, layer_indices):
    visualization_models = []
    for layer_idx in layer_indices:
        vis_model = Model(
            inputs=trained_model.input,
            outputs=trained_model.layers[layer_idx].output
        )
        visualization_models.append(vis_model)
    return visualization_models

# Aktivasyon haritalarını görselleştir
def plot_layer_activations(visualization_models, sample_data, layer_names, plt_size=(18, 12)):
    num_models = len(visualization_models)
    
    plt.figure(figsize=plt_size)
    
    for i, (vis_model, layer_name) in enumerate(zip(visualization_models, layer_names)):
        # Model çıktısını al
        activations = vis_model.predict(sample_data[np.newaxis, :])[0]
        
        # Aktivasyonları yeniden şekillendir
        if len(activations.shape) > 1:
            activations_flattened = activations.reshape(activations.shape[0], -1)
        else:
            # 1D aktivasyonları 2D'ye çevir
            activations_flattened = activations.reshape(1, -1)
        
        # PCA uygulanabilirse uygula, değilse doğrudan kullan
        if activations_flattened.shape[0] > 1 and activations_flattened.shape[1] > 1:
            pca = PCA(n_components=min(2, min(activations_flattened.shape)))
            activations_2d = pca.fit_transform(activations_flattened)
        else:
            # PCA uygulanamıyorsa, orijinal veriyi kullan
            activations_2d = activations_flattened
            
            # Veri 1D ise, ikinci boyut ekle
            if activations_2d.shape[0] == 1:
                activations_2d = np.vstack([activations_2d, np.zeros_like(activations_2d)])
        
        plt.subplot(1, num_models, i+1)
        
        # Aktivasyonları ısı haritası olarak görselleştir
        sns.heatmap(activations_2d, cmap='viridis')
        plt.title(f"Katman: {layer_name}")
        plt.tight_layout()
    
    return plt

# 3D veri görselleştirme işlevi
def visualize_3d_data_with_predictions(data, true_labels, predicted_labels=None, title="3D Veri Görselleştirmesi"):
    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Renk haritaları
    cmap_true = plt.cm.viridis
    cmap_pred = plt.cm.plasma
    
    # Gerçek etiketlere göre renklendirme
    scatter1 = ax.scatter(
        data[:, 0], data[:, 1], data[:, 2],
        c=true_labels,
        cmap=cmap_true,
        s=30,
        alpha=0.7,
        marker='o',
        label='Gerçek Sınıflar'
    )
    
    # Tahminler mevcutsa onları da göster
    if predicted_labels is not None:
        # Doğru ve yanlış tahminleri belirle
        correct = (true_labels == predicted_labels)
        
        # Yanlış tahminleri farklı şekilde göster
        incorrect_points = data[~correct]
        ax.scatter(
            incorrect_points[:, 0], 
            incorrect_points[:, 1], 
            incorrect_points[:, 2],
            c='red',
            s=80,
            alpha=0.8,
            marker='x',
            label='Yanlış Tahminler'
        )
    
    # Eksenleri ve başlığı ekle
    ax.set_xlabel('X Ekseni', fontsize=12)
    ax.set_ylabel('Y Ekseni', fontsize=12)
    ax.set_zlabel('Z Ekseni', fontsize=12)
    ax.set_title(title, fontsize=16, color='white', pad=20)
    
    # Renk çubuğu ekle
    cbar = plt.colorbar(scatter1, ax=ax, pad=0.1)
    cbar.set_label('Sınıf Etiketi', rotation=270, labelpad=20, fontsize=12)
    
    # Arka plan rengini ayarla 
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    
    # Izgarayı ayarla
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # Görünümü ayarla
    ax.view_init(elev=30, azim=45)
    
    plt.tight_layout()
    plt.legend()
    
    return fig, ax

# Animasyon oluşturma işlevi
def create_rotation_animation(data, labels, predictions=None):
    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Veriyi çiz
    scatter = ax.scatter(
        data[:, 0], data[:, 1], data[:, 2],
        c=labels,
        cmap='viridis',
        s=30,
        alpha=0.7
    )
    
    if predictions is not None:
        # Yanlış tahminleri göster
        incorrect = (labels != predictions)
        incorrect_points = data[incorrect]
        ax.scatter(
            incorrect_points[:, 0],
            incorrect_points[:, 1],
            incorrect_points[:, 2],
            c='red',
            s=80,
            marker='x'
        )
    
    ax.set_title("3D Veri Görselleştirmesi - Sınıflandırma Sonuçları", fontsize=16, color='white')
    
    # Renk çubuğu
    plt.colorbar(scatter, ax=ax, pad=0.1)
    
    # Eksen etiketleri
    ax.set_xlabel('X Ekseni')
    ax.set_ylabel('Y Ekseni')
    ax.set_zlabel('Z Ekseni')
    
    # Animasyon fonksiyonu
    def update(frame):
        ax.view_init(elev=30, azim=frame)
        return scatter,
    
    # Animasyonu oluştur (360 derece rotasyon)
    ani = FuncAnimation(
        fig, update, frames=np.arange(0, 360, 2),
        interval=50, blit=True
    )
    
    plt.close()  # Ekstra figürü gösterme
    return ani

# T-SNE görselleştirmesi için işlev
def visualize_tsne(data, labels, predictions=None, perplexity=30):
    # t-SNE uygula
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    data_tsne = tsne.fit_transform(data)
    
    plt.figure(figsize=(12, 10))
    
    # Veriyi görselleştir
    sns.scatterplot(
        x=data_tsne[:, 0], 
        y=data_tsne[:, 1], 
        hue=labels,
        palette="viridis", 
        s=100, 
        alpha=0.7
    )
    
    if predictions is not None:
        # Yanlış tahminleri göster
        incorrect = (labels != predictions)
        plt.scatter(
            data_tsne[incorrect, 0],
            data_tsne[incorrect, 1],
            c='red',
            s=150,
            marker='x',
            label='Yanlış Tahminler',
            alpha=0.8
        )
    
    plt.title("t-SNE Görselleştirmesi", fontsize=20)
    plt.xlabel("t-SNE Bileşen 1", fontsize=14)
    plt.ylabel("t-SNE Bileşen 2", fontsize=14)
    plt.legend(fontsize=12)
    plt.tight_layout()
    
    return plt

# Eğitim metriklerini görselleştirme işlevi
def plot_training_metrics(history):
    metrics = history.history
    
    plt.figure(figsize=(15, 6))
    
    # Doğruluk grafiği
    plt.subplot(1, 2, 1)
    plt.plot(metrics['accuracy'], label='Eğitim Doğruluğu', linewidth=2)
    plt.plot(metrics['val_accuracy'], label='Doğrulama Doğruluğu', linewidth=2)
    plt.title('Model Doğruluğu', fontsize=16)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Doğruluk', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Kayıp grafiği
    plt.subplot(1, 2, 2)
    plt.plot(metrics['loss'], label='Eğitim Kaybı', linewidth=2)
    plt.plot(metrics['val_loss'], label='Doğrulama Kaybı', linewidth=2)
    plt.title('Model Kaybı', fontsize=16)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Kayıp', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    return plt

# Ana işlev
def main():
    print("TensorFlow Sürümü:", tf.__version__)
    
    # Veri oluştur
    print("Veri oluşturuluyor...")
    data, labels = generate_complex_data(n_samples=5000)
    
    # Veriyi böl
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        data, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Veriyi standartlaştır
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Orijinal veriyi görselleştir
    print("3D veri görselleştiriliyor...")
    fig, ax = visualize_3d_data_with_predictions(data, labels, title="Orijinal 3D Veri Görünümü")
    plt.savefig("orijinal_veri_3d.png", dpi=300, bbox_inches='tight')
    
    # t-SNE görselleştirmesi
    print("t-SNE görselleştirmesi yapılıyor...")
    tsne_plt = visualize_tsne(data, labels)
    plt.savefig("tsne_veri_gorunumu.png", dpi=300, bbox_inches='tight')
    
    # Model oluştur
    print("Derin öğrenme modeli oluşturuluyor...")
    model = create_advanced_model(input_shape=(3,), num_classes=3)
    model.summary()
    
    # Modeli eğit
    print("Model eğitiliyor...")
    history = model.fit(
        X_train_scaled, y_train,
        batch_size=64,
        epochs=50,
        validation_split=0.2,
        verbose=1
    )
    
    # Eğitim metriklerini görselleştir
    print("Eğitim metrikleri görselleştiriliyor...")
    metrics_plt = plot_training_metrics(history)
    plt.savefig("egitim_metrikleri.png", dpi=300, bbox_inches='tight')
    
    # Modeli değerlendir
    print("Model değerlendiriliyor...")
    test_loss, test_acc = model.evaluate(X_test_scaled, y_test)
    print(f"Test doğruluğu: {test_acc:.4f}")
    
    # Tahminler yap
    print("Tahminler yapılıyor...")
    y_pred_prob = model.predict(X_test_scaled)
    y_pred = np.argmax(y_pred_prob, axis=1)
    
    # Sınıflandırma sonuçlarını görselleştir
    print("Sınıflandırma sonuçları görselleştiriliyor...")
    fig2, ax2 = visualize_3d_data_with_predictions(
        X_test_scaled, y_test, y_pred, 
        title="Model Tahminleri ile 3D Veri"
    )
    plt.savefig("siniflandirma_sonuclari_3d.png", dpi=300, bbox_inches='tight')
    
    # t-SNE ile tahminleri görselleştir
    print("t-SNE ile tahminler görselleştiriliyor...")
    tsne_pred_plt = visualize_tsne(X_test_scaled, y_test, y_pred)
    plt.savefig("tsne_tahminler.png", dpi=300, bbox_inches='tight')
    
    # Katman aktivasyonlarını görselleştir
    print("Katman aktivasyonları görselleştiriliyor...")
    layer_indices = [1, 3, 5, 8]  # İlgilenilen katmanların indeksleri
    layer_names = [model.layers[idx].name for idx in layer_indices]
    
    # Görselleştirme modellerini oluştur
    vis_models = create_visualization_model(model, layer_indices)
    
    # Örnek bir veri noktası seç
    sample_idx = 42
    sample_data = X_test_scaled[sample_idx]
    
    # Aktivasyonları görselleştir
    act_plt = plot_layer_activations(vis_models, sample_data, layer_names)
    plt.savefig("katman_aktivasyonlari.png", dpi=300, bbox_inches='tight')
    
    # 3D veri animasyonu oluştur
    print("3D veri animasyonu oluşturuluyor...")
    animation = create_rotation_animation(X_test_scaled, y_test, y_pred)
    animation.save('3d_veri_animasyonu.gif', writer='pillow', fps=15, dpi=100)
    
    # Modeli değerlendir
    from sklearn.metrics import classification_report, confusion_matrix
    
    print("\nSınıflandırma Raporu:")
    print(classification_report(y_test, y_pred))
    
    print("\nKarmaşıklık Matrisi:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Karmaşıklık matrisini görselleştir
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Karmaşıklık Matrisi', fontsize=16)
    plt.xlabel('Tahmin Edilen Sınıf', fontsize=12)
    plt.ylabel('Gerçek Sınıf', fontsize=12)
    plt.savefig("karmasiklik_matrisi.png", dpi=300, bbox_inches='tight')
    
    print("\nTüm görselleştirmeler tamamlandı ve kaydedildi.")

if __name__ == "__main__":
    main() 