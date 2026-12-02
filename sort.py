import os
import shutil

# Definisikan path ke direktori utama tempat folder 'Actor_01', 'Actor_02', dll. berada.
# Skrip ini mengasumsikan ia dijalankan dari dalam direktori tersebut, jadi kita gunakan '.'
# yang berarti 'direktori saat ini'.
source_path = 'C:/Users/annis/Documents/File Kuliah Mahar/smt7/Sound Embed/Dataset' 

# Definisikan pemetaan dari nomor emosi ke nama folder
emotion_map = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

print("Memulai proses pengorganisasian file audio RAVDESS...")

# 1. Buat folder untuk setiap emosi jika belum ada
for emotion_name in emotion_map.values():
    emotion_folder_path = os.path.join(source_path, emotion_name)
    if not os.path.exists(emotion_folder_path):
        os.makedirs(emotion_folder_path)
        print(f"Folder '{emotion_name}' berhasil dibuat.")

# 2. Iterasi melalui semua folder 'Actor_*'
# Kita mengasumsikan nama folder aktor selalu dimulai dengan 'Actor_'
actor_folders = [d for d in os.listdir(source_path) if os.path.isdir(os.path.join(source_path, d)) and d.startswith('Actor_')]

if not actor_folders:
    print("\nPERINGATAN: Tidak ada folder 'Actor_*' yang ditemukan di direktori ini.")
    print("Pastikan skrip ini berada di dalam direktori yang sama dengan folder-folder dataset (Actor_01, Actor_02, dll).")

total_files_moved = 0

for actor_folder in actor_folders:
    actor_path = os.path.join(source_path, actor_folder)
    
    # 3. Iterasi melalui semua file audio dalam folder aktor
    for filename in os.listdir(actor_path):
        if filename.endswith('.wav'):
            try:
                # 4. Ekstrak kode emosi dari nama file
                parts = filename.split('-')
                emotion_code = parts[2]
                
                # 5. Tentukan folder tujuan berdasarkan kode emosi
                if emotion_code in emotion_map:
                    destination_folder_name = emotion_map[emotion_code]
                    destination_path = os.path.join(source_path, destination_folder_name)
                    
                    # Path file sumber dan tujuan
                    source_file = os.path.join(actor_path, filename)
                    destination_file = os.path.join(destination_path, filename)
                    
                    # 6. Pindahkan file
                    shutil.move(source_file, destination_file)
                    total_files_moved += 1
            except IndexError:
                print(f"Melewati file dengan format nama tidak sesuai: {filename}")

print(f"\nProses selesai. Total {total_files_moved} file audio telah dipindahkan ke folder emosi yang sesuai.")