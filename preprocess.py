import os
import re
import json
import nltk
from nltk.tokenize import sent_tokenize

nltk.download('punkt')

def load_scripts(folder_path):
    scripts = {}
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder '{folder_path}' not found.")
    
    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(folder_path, filename)
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
                scripts[filename] = file.read()
    return scripts

def clean_script(script):
    script = re.sub(r'\[.*?\]', '', script)  
    script = re.sub(r'^\s*[A-Z][A-Z\s]+:.*$', '', script, flags=re.MULTILINE)  
    return script.strip()

def tokenize_script(script):
    return sent_tokenize(script)

def preprocess_scripts(folder_path):
    scripts = load_scripts(folder_path)
    for title, script in scripts.items():
        cleaned_script = clean_script(script)
        scripts[title] = tokenize_script(cleaned_script)
    return scripts

def main():
    folder_path = 'scripts'  
    try:
        scripts = preprocess_scripts(folder_path)
        with open('preprocessed_scripts.json', 'w', encoding='utf-8') as f:
            json.dump(scripts, f, ensure_ascii=False, indent=4)
        print("Scripts preprocessed and saved to 'preprocessed_scripts.json'!")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
