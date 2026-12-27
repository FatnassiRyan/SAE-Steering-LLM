import json
import os
from datasets import load_dataset

def generate_pure_code():
    sources = {
        'python': {
            'path': "code_search_net",
            'config': "python",
            'split': "train",
            'key': "whole_func_string",
            'iso': "py"
        },
        'java': {
            'path': "code_search_net",
            'config': "java",
            'split': "train",
            'key': "whole_func_string",
            'iso': "ja"
        },
        'php': {
            'path': "code_search_net",
            'config': "php",
            'split': "train",
            'key': "whole_func_string",
            'iso': "ph"
        }
    }
    
    data_train = []
    data_test = []
    save_path = './data'
    os.makedirs(save_path, exist_ok=True)

    for lang, cfg in sources.items():
        print(f"--- Loading of the specific dataset: {lang} ---")
        
        try:
            ds = load_dataset(cfg['path'], cfg['config'], split=cfg['split'], streaming=True, trust_remote_code=True)
            
            count = 0
            for entry in ds:
                code_text = entry[cfg['key']].strip()
                
                if "Copyright" in code_text[:100] or len(code_text) < 150:
                    continue
                
                code_snippet = "\n".join(code_text.split("\n")[:15])

                if count < 500:
                    data_train.append({"text": code_snippet, "lan": lang})
                elif count < 1000:
                    test_id = count - 500
                    data_test.append({
                        "id": test_id, 
                        "text": code_snippet, 
                        "lan": lang, 
                        "iso_639_3": cfg['iso']
                    })
                else:
                    break
                    
                count += 1

        except Exception as e:
            print(f"Error during processing of {lang}: {e}")

    # Final save
    with open(f'{save_path}/code_data.jsonl', 'w', encoding='utf-8') as f:
        for entry in data_train:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            
    with open(f'{save_path}/code_data_test.jsonl', 'w', encoding='utf-8') as f:
        for entry in data_test:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    print(f"\n Finalized! Directory : {save_path}")
    print(f"Total Train : {len(data_train)} | Total Test : {len(data_test)}")

if __name__ == "__main__":
    generate_pure_code()