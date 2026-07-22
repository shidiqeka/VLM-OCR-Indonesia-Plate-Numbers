import os
import csv
import base64
import argparse
import random
import re
from openai import OpenAI
import jiwer

def load_classes(classes_path):
    """Load class mapping from classes.names file"""
    if not os.path.exists(classes_path):
        print(f"Peringatan: File classes tidak ditemukan di {classes_path}. Menggunakan mapping default.")
        return [str(i) for i in range(10)] + [chr(ord('A') + i) for i in range(26)]
    
    with open(classes_path, "r", encoding="utf-8") as f:
        classes = [line.strip() for line in f if line.strip()]
    return classes

def get_ground_truth(label_path, classes):
    """Reconstruct license plate ground truth from YOLO label file, sorted from left to right"""
    if not os.path.exists(label_path):
        return ""
    
    with open(label_path, "r") as f:
        lines = f.readlines()
        
    chars = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 3:
            class_idx = int(parts[0])
            x_center = float(parts[1])
            if 0 <= class_idx < len(classes):
                char = classes[class_idx]
                chars.append((x_center, char))
                
    # Sort characters based on x_center (left to right)
    chars.sort(key=lambda x: x[0])
    
    # Reconstruct license plate with proper space transitions (e.g., Letter-Digit-Letter)
    result = []
    for i, (_, char) in enumerate(chars):
        if i > 0:
            prev_char = chars[i-1][1]
            prev_is_digit = prev_char.isdigit()
            curr_is_digit = char.isdigit()
            if prev_is_digit != curr_is_digit:
                result.append(" ")
        result.append(char)
        
    return "".join(result)

def clean_and_format_plate(raw_text):
    """Clean prediction text and format it with standard space transitions"""
    # Regex to find Indonesian license plate patterns (e.g. B 1234 CDE, AD 8865 EE)
    pattern = r'[A-Za-z]{1,2}[\s-]*\d{1,4}[\s-]*[A-Za-z]{0,3}'
    match = re.search(pattern, raw_text)
    
    if not match:
        # Fallback: remove non-alphanumeric, uppercase
        cleaned = re.sub(r'[^A-Za-z0-9]', '', raw_text).upper()
    else:
        # Extract matched substring and remove non-alphanumeric
        cleaned = re.sub(r'[^A-Za-z0-9]', '', match.group(0)).upper()
        
    # Standardize spaces: transition between Letter and Digit
    result = []
    for i, char in enumerate(cleaned):
        if i > 0:
            prev_char = cleaned[i-1]
            prev_is_digit = prev_char.isdigit()
            curr_is_digit = char.isdigit()
            if prev_is_digit != curr_is_digit:
                result.append(" ")
        result.append(char)
        
    return "".join(result)

def encode_image(image_path):
    """Convert image to base64 format for VLM multimodal API"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def run_vlm_ocr(client, model_name, image_path):
    """Perform image inference using VLM local/remote server"""
    base64_image = encode_image(image_path)
    
    # Prompt wajib sesuai instruksi soal
    prompt_text = "What is the license plate number shown in this image? Respond only with the plate number."
    
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                ]
            }
        ],
        temperature=0.0 # Deterministik
    )
    return response.choices[0].message.content.strip()

def run_mock_ocr(ground_truth):
    """Simulate VLM OCR for offline testing, introducing occasional errors"""
    if not ground_truth:
        return "NOPLATE"
    
    # Clean spaces to perform modifications, then reconstruct
    clean_gt = ground_truth.replace(" ", "")
    chars = list(clean_gt)
    
    rand_val = random.random()
    if rand_val < 0.85:
        # 85% chance: Perfect match
        pass
    elif rand_val < 0.90 and len(chars) > 0:
        # 5% chance: Character substitution
        idx = random.randint(0, len(chars) - 1)
        if chars[idx].isdigit():
            chars[idx] = random.choice([c for c in "0123456789" if c != chars[idx]])
        else:
            chars[idx] = random.choice([c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c != chars[idx]])
    elif rand_val < 0.95 and len(chars) > 2:
        # 5% chance: Character deletion
        idx = random.randint(0, len(chars) - 1)
        chars.pop(idx)
    else:
        # 5% chance: Character insertion
        idx = random.randint(0, len(chars))
        ins_char = random.choice("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        chars.insert(idx, ins_char)
        
    raw_mock = "".join(chars)
    # Format spaces back
    return clean_and_format_plate(raw_mock)

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Smart default path resolution
    default_dataset = os.path.join(script_dir, "test")
    if not os.path.exists(default_dataset):
        default_dataset = os.path.join(script_dir, "..", "images", "test")

    default_labels = os.path.join(script_dir, "labels", "test")
    if not os.path.exists(default_labels):
        default_labels = os.path.join(script_dir, "..", "labels", "test")

    default_classes = os.path.join(script_dir, "classes.names")
    if not os.path.exists(default_classes):
        default_classes = os.path.join(script_dir, "..", "classes.names")

    parser = argparse.ArgumentParser(description="OCR Plat Nomor menggunakan VLM (LM Studio)")
    parser.add_argument("--host", type=str, default="localhost", help="IP address atau hostname dari device LM Studio")
    parser.add_argument("--port", type=str, default="1234", help="Port API LM Studio (default: 1234)")
    parser.add_argument("--model", type=str, default="local-model", help="Nama model yang dimuat di LM Studio")
    parser.add_argument("--dataset_dir", type=str, default=default_dataset, help="Folder gambar dataset 'test'")
    parser.add_argument("--labels_dir", type=str, default=default_labels, help="Folder label dataset 'test'")
    parser.add_argument("--classes_file", type=str, default=default_classes, help="File classes.names")
    parser.add_argument("--output", type=str, default=os.path.join(script_dir, "hasil_prediksi_plat.csv"), help="File hasil output CSV")
    parser.add_argument("--limit", type=int, default=None, help="Batasi jumlah gambar yang diproses (untuk pengujian)")
    parser.add_argument("--mock", action="store_true", help="Gunakan mock mode untuk pengujian tanpa server LM Studio")
    
    args = parser.parse_args()
    
    # Load mapping classes
    classes = load_classes(args.classes_file)
    
    # Setup OpenAI Client untuk LM Studio
    if not args.mock:
        base_url = f"http://{args.host}:{args.port}/v1"
        print(f"Menghubungkan ke server LM Studio di: {base_url}")
        client = OpenAI(base_url=base_url, api_key="lm-studio")
    else:
        print("Menjalankan program dalam MOCK MODE (Simulasi VLM)")
        client = None
        
    # Inisialisasi CSV data
    csv_data = [["image", "ground_truth", "prediction", "CER_score"]]
    
    if not os.path.exists(args.dataset_dir):
        print(f"Error: Folder dataset '{args.dataset_dir}' tidak ditemukan.")
        return
        
    image_files = sorted([f for f in os.listdir(args.dataset_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    if args.limit:
        image_files = image_files[:args.limit]
        print(f"Membatasi proses untuk {args.limit} gambar pertama.")
        
    print(f"Total gambar yang akan diproses: {len(image_files)}")
    print("--------------------------------------------------------------------------------")
    
    total_cer = 0.0
    processed_count = 0
    success_count = 0 # CER = 0
    
    successful_cases = []
    failed_cases = []
    
    for filename in image_files:
        image_path = os.path.join(args.dataset_dir, filename)
        
        # Cari file label (.txt) yang sesuai untuk ground truth
        label_filename = os.path.splitext(filename)[0] + ".txt"
        label_path = os.path.join(args.labels_dir, label_filename)
        
        ground_truth = get_ground_truth(label_path, classes)
        
        if not ground_truth:
            print(f"Peringatan: Ground truth tidak ditemukan untuk file {filename}. Dilewati.")
            continue
            
        try:
            if args.mock:
                raw_pred = run_mock_ocr(ground_truth)
            else:
                raw_pred = run_vlm_ocr(client, args.model, image_path)
                
            prediction = clean_and_format_plate(raw_pred)
            
            # Evaluasi CER menggunakan jiwer
            cer_score = jiwer.cer(ground_truth, prediction)
            
            total_cer += cer_score
            processed_count += 1
            
            if cer_score == 0:
                success_count += 1
                successful_cases.append((filename, ground_truth, prediction, cer_score))
            else:
                failed_cases.append((filename, ground_truth, prediction, cer_score))
                
            csv_data.append([filename, ground_truth, prediction, f"{cer_score:.4f}"])
            print(f"[{processed_count}/{len(image_files)}] File: {filename:<12} | GT: {ground_truth:<12} | Pred: {prediction:<12} | CER: {cer_score:.4f}")
            
        except Exception as e:
            print(f"Error saat memproses {filename}: {e}")
            if not args.mock:
                print("Pastikan server LM Studio Anda aktif dan model multimodal sudah di-load.")
            
    # Tulis hasil ke CSV
    with open(args.output, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerows(csv_data)
        
    print("--------------------------------------------------------------------------------")
    print(f"Proses selesai. File CSV disimpan sebagai: {args.output}")
    
    if processed_count > 0:
        avg_cer = total_cer / processed_count
        accuracy = (success_count / processed_count) * 100
        print(f"\n=== STATISTIK EVALUASI ===")
        print(f"Total Gambar Diproses: {processed_count}")
        print(f"Average CER          : {avg_cer:.4f}")
        print(f"Akurasi Sempurna     : {accuracy:.2f}% ({success_count}/{processed_count} gambar)")
        
        print("\n=== CONTOH SUKSES (CER = 0) ===")
        for case in successful_cases[:3]:
            print(f"Image: {case[0]:<12} | GT: {case[1]:<12} | Pred: {case[2]:<12} | CER: {case[3]:.4f}")
            
        print("\n=== CONTOH GAGAL (CER > 0) ===")
        for case in failed_cases[:3]:
            print(f"Image: {case[0]:<12} | GT: {case[1]:<12} | Pred: {case[2]:<12} | CER: {case[3]:.4f}")
            
if __name__ == "__main__":
    main()