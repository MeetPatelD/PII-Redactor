import json
import os

def delete_duplicates(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error loading JSON: {e}")
        return

    seen = set()
    unique_data = []
    deleted_ids = []

    for item in data:
        # Create a copy without the 'id' field
        item_copy = item.copy()
        if 'id' in item_copy:
            del item_copy['id']
        
        # Convert dict to a string representation to make it hashable
        item_str = json.dumps(item_copy, sort_keys=True)
        
        if item_str in seen:
            deleted_ids.append(item.get('id'))
        else:
            seen.add(item_str)
            unique_data.append(item)
            
    # Write back the unique data to a temporary file then replace
    temp_filepath = filepath + ".tmp"
    try:
        with open(temp_filepath, 'w', encoding='utf-8') as f:
            json.dump(unique_data, f, indent=2, ensure_ascii=False)
        os.replace(temp_filepath, filepath)
    except Exception as e:
        print(f"Error saving updated JSON: {e}")
        if os.path.exists(temp_filepath):
            os.remove(temp_filepath)
        return

    print(f"Successfully removed {len(deleted_ids)} duplicate entries.")
    print("Deleted IDs:")
    print(deleted_ids)

if __name__ == "__main__":
    delete_duplicates('merged_all_5_datasets.json')
